#!/usr/bin/env bash
# mixed-arena-launch.sh - start two Strata engines (CUDA lane + HIP lane) sharing one expert arena.
# See docs/mixed-arena-3080-7900xtx.md. Compile/syntax-checked only; first box run fixes flags from logs.
set -euo pipefail

STRATA="" CUDA_EXE="" HIP_EXE="" MODEL="" ARENA=""
CUDA_PORT=8096 HIP_PORT=8097
READY_TIMEOUT=1800          # first arena fill can take a while (pack read from disk)
KEEP_ARENA=1

usage() {
  cat <<'USAGE'
usage: scripts/mixed-arena-launch.sh --strata DIR --cuda-exe PATH --hip-exe PATH --model PATH --arena PATH
          [--cuda-port N] [--hip-port N] [--ready-timeout SECONDS] [--no-keep-arena]

  --strata       checkout of this fork (contains terminal/serve/server.py)
  --cuda-exe     engine binary built with CUDA backend (sm_86 for the 3080)
  --hip-exe      engine binary built with HIP backend (gfx1100 for the 7900 XTX)
  --model        model pack path (MUST be the same pack both lanes will serve; the arena
                 header carries the pack hash and a mismatched pack is refused)
  --arena        arena file path on a dedicated tmpfs WITHOUT per-user quota (NOT /dev/shm -
                 see pitfall 1 in the runbook)
USAGE
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --strata) STRATA=$2; shift 2;;
    --cuda-exe) CUDA_EXE=$2; shift 2;;
    --hip-exe) HIP_EXE=$2; shift 2;;
    --model) MODEL=$2; shift 2;;
    --arena) ARENA=$2; shift 2;;
    --cuda-port) CUDA_PORT=$2; shift 2;;
    --hip-port) HIP_PORT=$2; shift 2;;
    --ready-timeout) READY_TIMEOUT=$2; shift 2;;
    --no-keep-arena) KEEP_ARENA=0; shift 1;;
    -h|--help) usage;;
    *) echo "unknown arg: $1" >&2; usage;;
  esac
done
[ -n "$STRATA" ] && [ -n "$CUDA_EXE" ] && [ -n "$HIP_EXE" ] && [ -n "$MODEL" ] && [ -n "$ARENA" ] || usage

log() { printf '[mixed-arena %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { log "FATAL: $*"; exit 1; }

# ---------- preflight ----------
SERVER_PY="$STRATA/terminal/serve/server.py"
[ -f "$SERVER_PY" ] || die "server.py not found at $SERVER_PY (bad --strata?)"
[ -x "$CUDA_EXE" ] || die "cuda engine not executable: $CUDA_EXE"
[ -x "$HIP_EXE" ]  || die "hip engine not executable: $HIP_EXE"
[ -e "$MODEL" ]    || die "model not found: $MODEL"
command -v nvidia-smi >/dev/null && nvidia-smi -L | grep -qi '3080' \
  && log "nvidia: $(nvidia-smi -L | grep -i '3080' | head -1)" || log "WARN: no RTX 3080 in nvidia-smi -L"
if command -v rocm-smi >/dev/null; then rocm-smi --showproductname 2>/dev/null | grep -i '7900' \
  && true || log "WARN: rocm-smi does not name a 7900 XTX"; else log "WARN: rocm-smi missing"; fi

case "$ARENA" in
  /dev/shm/*|/run/user/*) die "arena path is on a quota'd tmpfs; use a dedicated mount (runbook pitfall 1)";;
esac
ARENA_DIR=$(dirname "$ARENA"); mkdir -p "$ARENA_DIR"
AVAIL_KB=$(df -k --output=avail "$ARENA_DIR" | tail -1 | tr -d ' ')
[ "$AVAIL_KB" -gt 52428800 ] || die "arena filesystem has ${AVAIL_KB} KB free; IQ3_S arena needs ~50 GB"
MEM_AVAIL_KB=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
[ "$MEM_AVAIL_KB" -gt 62914560 ] || log "WARN: MemAvailable ${MEM_AVAIL_KB} KB; ~60 GB+ recommended on top of OS/apps"
for p in "$CUDA_PORT" "$HIP_PORT"; do
  (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null && { exec 3>&- 3<&-; die "port $p already in use"; } || true
done

# ---------- CPU split: disjoint physical-core sets, box-wide worker budget ----------
TOTAL=$(nproc)
HIP_CORES=$(( TOTAL * 3 / 5 )); [ "$HIP_CORES" -ge 4 ] || HIP_CORES=4
CUDA_CORES=$(( TOTAL - HIP_CORES )); [ "$CUDA_CORES" -ge 4 ] || CUDA_CORES=4
HIP_SET="0-$((HIP_CORES-1))"
CUDA_SET="$HIP_CORES-$((HIP_CORES+CUDA_CORES-1))"
# Threads on lane workers are CPU-expert-pool capacity; dual-channel DDR5 cannot feed two wide pools
# (runbook pitfall 5). Keep each lane's workers to its core count and let Strata default lower if tighter.
HIP_WORKERS=$HIP_CORES
CUDA_WORKERS=$CUDA_CORES
log "cpu split: HIP lane cores $HIP_SET ($HIP_WORKERS workers), CUDA lane cores $CUDA_SET ($CUDA_WORKERS workers)"

# ---------- per-lane run configs ----------
WORK=$(mktemp -d /tmp/mixed-arena.XXXXXX)
mk_cfg() { # name exe port
  cat > "$WORK/$1.json" <<JSON
{
  "exe": "$2",
  "args": ["--model", "$MODEL", "--shared-expert-arena", "$ARENA", "--ple-io", "direct", "--pool-workers", "$4"],
  "cwd": "$STRATA",
  "model_name": "mixed-arena-$1",
  "gpu": [0]
}
JSON
}
mk_cfg hip  "$HIP_EXE"  "$HIP_PORT"  "$HIP_WORKERS"
mk_cfg cuda "$CUDA_EXE" "$CUDA_PORT" "$CUDA_WORKERS"

HIP_PID="" CUDA_PID=""
cleanup() {
  [ -n "$CUDA_PID" ] && kill "$CUDA_PID" 2>/dev/null || true
  [ -n "$HIP_PID" ]  && kill "$HIP_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  if [ "$KEEP_ARENA" -eq 0 ]; then rm -f "$ARENA"; log "arena removed"; else log "arena kept at $ARENA"; fi
}
trap cleanup EXIT INT TERM

wait_ready() { # port name timeout
  local end=$(( $(date +%s) + $3 ))
  while [ "$(date +%s)" -lt "$end" ]; do
    if curl -fsS "http://127.0.0.1:$1/health" >/dev/null 2>&1; then log "$2 lane ready on :$1"; return 0; fi
    kill -0 "$4" 2>/dev/null || { log "FATAL: $2 lane died while starting; log: $WORK/$2.log"; exit 1; }
    sleep 3
  done
  die "$2 lane not ready after ${3}s; log: $WORK/$2.log"
}

# ---------- lane B first (HIP): fills the arena ----------
log "starting HIP lane (7900 XTX) on :$HIP_PORT - fills the arena first"
( exec -a strata-hip env HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES='' \
    taskset -c "$HIP_SET" python3 "$SERVER_PY" --engine strata --config "$WORK/hip.json" --port "$HIP_PORT" \
    --ready-file "$WORK/hip.ready" ) >"$WORK/hip.log" 2>&1 &
HIP_PID=$!
wait_ready "$HIP_PORT" HIP "$READY_TIMEOUT" "$HIP_PID"

# ---------- lane A (CUDA): attaches to the filled arena ----------
log "starting CUDA lane (3080) on :$CUDA_PORT - attaches to the shared arena"
( exec -a strata-cuda env CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES='' \
    taskset -c "$CUDA_SET" python3 "$SERVER_PY" --engine strata --config "$WORK/cuda.json" --port "$CUDA_PORT" \
    --ready-file "$WORK/cuda.ready" ) >"$WORK/cuda.log" 2>&1 &
CUDA_PID=$!
wait_ready "$CUDA_PORT" CUDA "$READY_TIMEOUT" "$CUDA_PID"

log "both lanes up. endpoints: CUDA http://127.0.0.1:$CUDA_PORT  HIP http://127.0.0.1:$HIP_PORT"
log "logs: $WORK/{hip,cuda}.log - Ctrl+C stops both lanes"
wait
