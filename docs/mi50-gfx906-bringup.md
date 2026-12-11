# Stage M1: Dual MI50 (gfx906) stock-Strata bring-up

Status: runbook + reviewed patch applied in this fork (commit `867c2701a`). NOTHING here is
box-tested; the authoring environment has no ROCm and no MI50. Numbers quoted are the patch
author's self-reported measurements, not ours. Fork-only; never upstream.

Scope: stock Strata v0.2.29 on the two loaned MI50 16 GB cards. This runbook is also the
substrate for the separate custom swarm build (azjhf-dev/inference), but nothing swarm-specific
lives here.

## Hardware target

- 2x AMD Instinct MI50 16 GB (Vega 20, gfx906), 32 GB HBM2 total, 1-year loan.
  Constraints: no BF16, no WMMA (no matrix cores), no XNACK, wave64.
- Host: Threadripper 1920X, 128 GB DDR4. Strata pins the 21.76 GB PLE n-gram table in host
  RAM - 128 GB is comfortably over the author's 64 GB minimum.
- PSU/cooling CHECK FIRST: MI50 is a passively cooled server card (~300 W each). It needs
  real chassis airflow (shroud or high-static-pressure fans) and ~600 W GPU power budget plus
  the 1920X. Verify PSU headroom and airflow before the first long run.

## Source base

- Our fork branch `mixed-arena-3080-7900xtx`, pinned at upstream v0.2.29 (3c18849) plus our
  commits. The patch was authored against exactly v0.2.29 commit 3c18849 and applied cleanly.
- Patch source: omgraae/strata-gfx906-qwen4 (https://github.com/omgraae/strata-gfx906-qwen4,
  MIT, created 2026-12-09, 1 star, single author, UNPROVEN outside his box).

## Patch review verdict (read before use; 185 lines, 6 files, +70/-7)

What it does:
1. `kv_fp8.hpp` - HIP gets `__attribute__((always_inline)) inline` instead of CUDA's
   `__forceinline__` (Clang 24 compat). CUDA path unchanged.
2. `strata_hip.h` - undefines HIP's legacy `__noinline__` macro that corrupts GCC 16
   libstdc++ attribute names; adds missing hipCompat mappings (memset2D, PCI bus id, P2P
   attrs, error enums, occupancy).
3. `conversation_copy.hpp` - the important one: on gfx906 (no XNACK), hipMemcpyAsync
   to/from pageable host heap reliably triggers VM_L2_PROTECTION_FAULT (hang before turn
   checkpoints, crash ~100 s in, even with HSA_ENABLE_SDMA=0). The patch stages all
   Device<->Host copies through a 4 MB portable pinned bounce buffer, mutex-guarded,
   `STRATA_HIP_GFX906`-gated.
4-6. `kv_q8.cu`, `native_qsa_indexer.cu`, `verify_kernels.cu` - enable the grouped/deferred
   kernel variants on gfx906 that upstream marked CUDA-only; other HIP targets keep the
   existing code paths.

Risk assessment: everything is gated behind `STRATA_HIP_GFX906` or HIP-only compile fixes;
CUDA (3080) and RDNA3 (7900 XTX) paths are untouched. The CUDA-only-to-gfx906 promotions
(items 4-6) are the least-proven part - they built and ran on the author's box but had no
prior HIP testing upstream. Acceptable as fork-only experimental; treat any odd decode
output on MI50 as suspect here first.

## Build

- ROCm: TheRock nightly at /opt/rocm (author tested 10.3.0a20261129, HIP 7.18, Clang 24,
  GCC 16 libstdc++). Pinned ROCm 5.7.1 is the fallback if TheRock moves; do not mix.
- Configure: `-DSTRATA_HIP_GFX906=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON`
  with TheRock Clang.

## Model prep (from the author's repo scripts)

- Model: ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (3.25 bpw, 15.54 GB, 100.2% BF16
  5-benchmark recovery) + Qwen4-35B-A3B-ngram-Q8_0.gguf (21.76 GB PLE table, host-pinned).
- Steps: split the 40-layer trunk (`qwen4_split_gguf.py`), build the IQ pack
  (`iq_pack.py --compat-bf16`), extract the blk.40 MTP drafter (`qwen4_mtp_rt.py`),
  generate the 40x256 expert profile (`make_profile.py`).

## Run config (author's example + OUR REQUIRED ADDITIONS)

Base: `"parallel": 2`, `--max-context 262144 --kv int8` (2x256K = 512K total),
`--prefill 2048 --no-prefill-borrow`, `--mtp ... --spec 3 --pipeline-windows 2`,
`"env_to_user": true`. Keep `--batch-mtp` OFF: pipelined groups beat batched MTP head-to-head
(112.5 vs 94.5 tok/s at 2-way) and 4 per-slot drafters OOM GPU 1. Solo requests still get
MTP speculation automatically.

REQUIRED additions for Qwen4-35B (our fix for upstream #9245, fork commit 23a08eb1a):
- `"qwen4_strict_thinking": true`
- args: `"--eos-ids", "248046"`
Without BOTH, long thinking turns die mid-thought on <|endoftext|> (248044) with an empty
reply - the model writes it as a document separator ~16K tokens into thinking. Details:
azjhf-dev/inference docs/strata-qwen4-thinking-eos-9245.md.

## Expected numbers (AUTHOR-REPORTED, unverified on our box)

- Solo decode 89-141 tok/s (MTP spec 3, 78% draft accept); 94-123 tok/s at 103K context.
- 2-way parallel 112.5 tok/s (pipelined groups). 4-way 145 engine tok/s (86 effective).
- Cold prefill ~621-750 tok/s (no matrix cores - prefill is the weak side).
- Warm prompt cache 99.7-99.98% hit; 103K prompt re-ingest 171 ms.
- 100% expert residency (all 10,240 experts + MTP + 512K int8 KV in 32 GB), host CPU 3.3%,
  0 crashes over 9+ hours of agentic coding.

## Validation checklist for the box

1. Build with the flags above; expect zero warnings-as-errors.
2. Load IQ3_XXS + PLE table; confirm both GPUs show expert residency (author saw 4.14 GiB
   free on GPU 0, 1.85 GiB on GPU 1).
3. Watch for VM_L2_PROTECTION_FAULT in dmesg during the first checkpointed turn - its
   absence is the bounce buffer working.
4. Send a long-thinking prompt (the #9245 diorama prompt) - thinking must run to completion
   with the strict-thinking config on.
5. Measure: solo decode, 2-way parallel, prefill, cache hit rate. Compare against the table
   above; report deltas.
