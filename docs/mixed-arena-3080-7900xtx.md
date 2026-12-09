# Mixed-vendor Strata: two decode streams, one shared expert arena (3080 + 7900 XTX)

One Linux PC, two independent Strata engines, one copy of the experts in RAM:

- **Lane A:** CUDA engine on the RTX 3080 10 GB (sm_86)
- **Lane B:** HIP engine on the RX 7900 XTX 24 GB (gfx1100)
- **Shared:** one expert arena in RAM (`--shared-expert-arena FILE`, MAP_SHARED), filled once by the
  first engine to start, mapped by the second. The arena header carries the model pack hash, so both
  engines must load the SAME pack; a different model is refused.
- **Not shared:** each engine keeps its own dense weights and hot-expert cache in its own VRAM, its own
  KV/session state, its own requests, its own OpenAI endpoint. A slow lane only slows its own requests.

This is the GPU-per-lane topology from upstream issues
[#127](https://github.com/Niko1221/Strata/issues/127) and
[#5889](https://github.com/Niko1221/Strata/issues/5889), run across makes. It is the ONLY multi-GPU
topology that crosses CUDA + HIP: layer split and stock replicas are same-make only ("an engine drives
one make of card", docs/MULTI_GPU.md), and split_serve is prefill/decode handover, not two streams. The
arena itself is cross-make capable - it holds the pack's bytes and each engine registers them with its
own runtime, which is what [#4000](https://github.com/Niko1221/Strata/issues/4000) did across CUDA + HIP.

Upstream's stock replica mode (`"replicas": 2` + `"replica_shared_arena": true`,
`terminal/serve/replicas.py`) does exactly this layout but starts both lanes with ONE engine executable,
so it stays same-make. This runbook hand-launches two per-backend engines instead.

## Requirements

- One PC with both cards installed, Linux. (Ash: the 3080 is currently a standalone box - one card has
  to move, or this waits.)
- This branch checked out twice is NOT needed: one checkout, two engine builds (below).
- CUDA 13 toolkit (sm_86 build) and ROCm (gfx1100 build) on the same machine.
- The same model pack for both lanes. Reference: Qwen3.8-Flash-Next IQ3_S (GSQ-RCO); its arena is
  ~50 GB. IQ3_XXS shrinks the arena at some quality cost.
- RAM: arena (~50 GB for IQ3_S) + two engines' host-side overhead + session/parking headroom.
  Plan 96 GB minimum, 128 GB comfortable. The launcher checks `MemAvailable` before starting.
- An arena location with no per-user tmpfs quota. `/dev/shm` is quota'd by logind on many distros and a
  50 GB arena dies silently at ~80% ("Disk quota exceeded", engine exits with no message - #5889
  pitfall 1). Use a dedicated tmpfs mount, e.g. `sudo mount -t tmpfs -o size=56G tmpfs /mnt/strata-arena`.

## Build both engines (once)

From this checkout (see upstream docs/SOURCE_INSTALL.md for full dependency lists):

```
# CUDA engine, sm_86 for the 3080
cmake -S engine -B build-cuda -DSTRATA_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=86 ...
# HIP engine, gfx1100 for the 7900 XTX
cmake -S engine -B build-hip  -DSTRATA_BACKEND=hip -DCMAKE_HIP_ARCHITECTURES=gfx1100 ...
```

Exact configure flags follow upstream's build docs for the pinned release; fix first-run errors from the
build logs. Both builds must come from the SAME commit (the arena is version-checked through the pack,
and matched behavior matters for any future session tooling).

## Run

```
scripts/mixed-arena-launch.sh \
  --strata /path/to/this/checkout \
  --cuda-exe build-cuda/<engine-binary> --hip-exe build-hip/<engine-binary> \
  --model /path/to/qwen3.8-flash-next-iq3_s.pack-or-gguf \
  --arena /mnt/strata-arena/iq3s.arena
```

What the launcher does:

1. Pre-flight: both cards visible (`nvidia-smi`, `rocm-smi`), arena filesystem big enough and not
   `/dev/shm`, RAM floor free, ports free.
2. Starts lane B (HIP, 7900 XTX) FIRST with `--shared-expert-arena $ARENA`: the first engine fills the
   arena (~10 s per #5889; first-ever fill reads the pack). Waits for `/health`.
3. Starts lane A (CUDA, 3080) against the same arena file: it attaches and skips the fill. Waits for
   `/health`.
4. Pins each lane to disjoint physical CPU cores (`taskset`) and budgets `--pool-workers` BOX-WIDE:
   dual-channel DDR5 cannot feed two wide CPU expert pools at once - #5889 measured two widened pools
   collapsing both engines to 27-47 tok/s. Default split: 60% of physical cores to the HIP lane
   (slower card-side caches miss to RAM more), 40% to the CUDA lane, workers sized per lane.
5. Pins `--ple-io direct` on both lanes (#5889 pitfall 2: otherwise RAM use depends on start order).
6. Prints both endpoints (default 8096 CUDA, 8097 HIP). Ctrl+C stops both lanes and leaves the arena
   file for the next start (delete it to reclaim RAM).

## Verify (needs the box)

- Each lane's startup log names the shared arena and says whether it filled or attached.
- `curl localhost:8096/health` and `localhost:8097/health` both ready; a chat request on each answers.
- Two concurrent requests (one per lane) decode independently; `free -g` shows ONE arena's worth of
  expert RAM, not two.
- Expectations: each lane decodes at roughly its single-card speed minus ~10-15% when both are busy
  (#5889: 5090 160-205 -> 139-186, 3090s ~110-127 -> ~90-125 tok/s, all-NVIDIA). The wall when both
  lanes miss to RAM is system memory bandwidth, not either card.
- HIP caveat (#4514): the amdgpu driver accounts the shared arena against the HIP process. With one HIP
  lane this is the mild case, but if lane B fails to start with an allocation error, the arena plus
  lane B's own working set exceeded the driver's budget - shrink the arena quant or raise RAM.

## Roadmap ("three worlds" = Ash's three GPU families: Blackwell sm_120, Ampere sm_86, RDNA3 gfx1100)

- **Stage 1 (this branch):** fork + this runbook + the launcher. No engine changes.
- **Stage 2:** audit our hipfire gfx1100 work (azjhf-dev/hipfire, branch daisyrose-128k-dflash-gfx1100)
  against Strata's HIP backend; bake in what survives contact with Strata's formats (hipfire's kernels
  are tied to its own quant formats, so expect tuning/launch-config ports rather than wholesale kernel
  drops). Benefits the 7900 XTX lane here and any gfx1100 Strata box.
- **Stage 3:** audit JakeATX/llamAmpere (sm_86 llama.cpp fork) against Strata's CUDA backend the same
  way; bake what maps. Benefits the 3080 lane.
- **Stage 4:** box validation on Ash's hardware, then a tiny request router in front of the two
  endpoints (conversation-sticky, like upstream replicas' routing) if he wants one front door.

Standing rules (FORK.md): fork-only, nothing upstream without Ash's approval, nothing spent. Everything
above the launcher/runbook level is untested until it runs on his box.
