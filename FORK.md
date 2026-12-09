# azjhf-dev/Strata (fork of Niko1221/Strata)

Ash's Strata fork. Purpose: the mixed-vendor two-decode-stream build for his RTX 3080 10 GB (CUDA, sm_86)
+ RX 7900 XTX 24 GB (HIP, gfx1100) with one shared expert arena in RAM, plus baking our hipfire (gfx1100)
and LlamAmpere (Ampere) kernel work into Strata where each piece fits best.

## Standing rules (from Ash)

- Everything stays in this fork. NOTHING goes upstream (issues, PRs, comments) without Ash's explicit
  approval first. ("No don't push to upstream it's a waste of time just stick to the fork", 2026-11-23,
  re: the Basalt fork; same rule applied here.)
- Nothing spent: no cloud GPUs, no paid CI.
- GPU work is compile/syntax-checked only on our side; Ash runs it on his boxes.

## Pin

Branch `mixed-arena-3080-7900xtx` is based on upstream tag **v0.2.29** (`3f72fa282`), the current release
line at fork time (upstream main last pushed 2026-12-08). The shared-arena replica support
(`terminal/serve/replicas.py`, `replica_shared_arena`) and the engine's `--shared-expert-arena` flag are
both in this pin.

## Layout

- `docs/mixed-arena-3080-7900xtx.md` — the runbook: layout, build, run, verify, pitfalls, roadmap.
- `scripts/mixed-arena-launch.sh` — two-engine launcher (one CUDA engine + one HIP engine, one arena file).

## Upstream links this builds on

- Engine replicas + shared arena: `terminal/serve/replicas.py` (upstream, same-make only)
- GPU-per-lane experiment: https://github.com/Niko1221/Strata/issues/127
- Three-engine shared-arena benchmark: https://github.com/Niko1221/Strata/issues/5889
- Cross-make arena precedent (CUDA + HIP): https://github.com/Niko1221/Strata/issues/4000
- HIP shared-arena accounting caveat: https://github.com/Niko1221/Strata/issues/4514
