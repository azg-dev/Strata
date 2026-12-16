# Stage 3 audit: JakeATX/llamAmpere sm_86 kernels vs Strata's CUDA backend

Status: source audit only, nothing compiled or run. Both sides pinned: Strata v0.2.29
(our branch mixed-arena-3080-7900xtx), llamAmpere v0.9.0.5 (commit 0529f0c80,
upstream JakeATX/llamAmpere, MIT license - attribution required on any port, same
as engine/src/kernels/cuda/native_moe.cu already carries).

llamAmpere is llama.cpp mainline v1.0 tuned for RTX 30-series (Ampere, sm_86), 8-24 GB.
Every llamAmpere number below is JakeATX's own measurement on their cards, not ours.

## The wall: engine ABIs are disjoint, wire formats only half-shared

llamAmpere kernels are ggml graph ops registered into the ggml-cuda backend
(ggml/src/ggml-cuda/, 715 files). Strata's CUDA backend is its own engine
(engine/src/kernels/cuda, q4lite, prefill). There is no drop-in kernel reuse: same
structural conclusion as the stage-2 hipfire audit.

Closer than hipfire on formats, though: both sides consume GGUF containers. But the
quant types inside differ - llamAmpere's ATX packs are IQ4_XS bulk + upgraded structural
tensors; Strata's q4_lite lane is GGUF-family IQ3_XXS (ISTA GSQ-RCO). Kernels are
quant-type-specific, so the shared container does not make kernels portable.

## What llamAmpere has for sm_86

- SJ-KVaRN 4-bit KV (the flagship): WHT-rotated K4/V4 sealed body records with a
  Q8_0 (or TQ6_0) sink + ring staging area, sealed in a separate maintenance graph so
  decode graphs stay clean; exact prompt checkpoints; fattn-sjkvarn-stream decode for
  1-8 query rows with cp.async rings, occupancy-query-selected 2/4/6-stage pipelines,
  and scale absorption (K scales folded into Q operands, V scales into attention
  operands) to skip integer rounding. Prefill reuse expands packed KV once into f16
  scratch and calls the f16 MMA path. Docs: docs/development/sjkvarn-cuda.md.
- TurboQuant KV types (turbo2..turbo6, runtime-only, WHT-rotated; docs/KV-cache-quantization.md).
- Dynamic Tiered KV (--kv-tier auto, kv-tier-buf.cu): VMM-backed spillover of KV into
  host RAM when context exceeds VRAM, with headroom planning so prompt micro-batch
  promotion doesn't force unnecessary spills. Claimed across all 5 VRAM tiers with
  0 OOM, <=1e-6 KLD and 100% Top-1 vs all-VRAM.
- Ampere MoE: ai4-* kernel family (ai4-qwen4-fast, ai4-qwen4-moeglu, ai4-exp-turbo,
  ai65-coop128...) tuned for IQ4_XS on sm_86; claimed 370.0 tok/s decode at 100K
  1-card on a 3090 (24 GB HQ 4.6 bpw + DFlash 2).
- Physical 10 GB 3080 numbers (10qwen4 preset): 166.1 tok/s decode at ~100K, 4,755
  tok/s prefill, 262,144 context fit, KLD 0.047 / Top-1 92.8% at 3.1 bpw. The only
  physical-3080 Qwen4-35B-A3B measurements we know of anywhere.
- Multi-card: 2-card replica and tensor split with asymmetric --slot-ctx, NVIDIA-only.
- Drafters: native MTP head + DFlash 2 + DSpark; adaptive LSA (latent sparse attention)
  with CUDA graph reuse for Qwen3.8 Flash Next.

## What Strata already has on CUDA

- kv_q4.cu: Q4_0 KV with FWHT-256 rotation (PR #21, code-martin) plus deterministic
  group maximum and KV streaming (kv_stream.cu). Same idea family as SJ-KVaRN,
  different codec and different rotation size.
- Host-RAM KV already exists: KV_PREFETCH.md (STRATA_KV_PREFETCH=1) overlaps streamed
  KV uploads from system RAM with prefill compute, validated on dual 3080 20 GB at
  131K context with 32,768 resident KV cells. What it lacks vs llamAmpere: automatic
  mid-decode tier engagement and headroom planning; Strata's is an opt-in prefill-side
  overlap, not a decode-time tier.
- VRAM_ELASTIC: segmented VMM expert-cache map/unmap, NVIDIA-only, expert cache only
  (not KV). Strata's memory model is expert-arena-centric; the experts are the tiered
  bulk, KV is comparatively small.
- MoE: native_moe.cu (itself adapted from pinned ggml moe-weighted-reduction, MIT),
  moe_sh9_q4.cuh, moe_tc_kq_w64.cuh, prefill/moe_fused_iq.cu, q4lite engine. Mature.
- Attention/drafter: native_flash_attn.cu, mla_latent_attn*, native_qsa_indexer/score
  (sparse indexer), dflash2.cu. GDN hybrid state via q4_gdn* family.

## Verdict per subsystem

- KV codec: parity. Both do WHT-rotated 4-bit KV. Port nothing structural. If stage-4
  box validation shows KV overhead at speculative widths, the borrowable techniques are
  SJ-KVaRN's maintenance-graph delayed sealing, scale absorption, and occupancy-selected
  ring depth - all scheduling, not math. Low priority.
- KV capacity: partial parity. Strata tiers KV to RAM for prefill (KV_PREFETCH);
  llamAmpere additionally auto-tiers during decode with headroom planning. The portable
  piece is the policy (--kv-tier auto engagement + headroom accounting), not the code.
  Defer unless stage 4 shows the 3080 lane KV-bound at target contexts.
- MoE kernels: no port. llamAmpere's MoE edge is tied to IQ4_XS packs; our lane is
  IQ3_XXS. Strata's CUDA MoE is its mature side. Revisit only if stage 4 shows the
  3080 lane MoE-bound.
- Drafter/attention/multi-card: nothing. Both have DFlash 2 and a sparse indexer;
  llamAmpere multi-card is NVIDIA-only and doesn't transfer to the cross-vendor arena.
- Config knowledge (adopt now, zero code): the 10qwen4 preset's physical 3080 numbers
  are stage-4 validation targets. A tuned sm_86 stack on exactly Ash's card does
  166 tok/s decode / 4.8K prefill / 262K ctx at 3.1 bpw, KLD 0.047. If our 3080 lane
  lands far under that, the gap is ours to explain.

## Decision

Stage 3 conclusion: audit done. One immediate, code-free adoption - record the 10qwen4
physical-3080 targets for the stage-4 box validation. Two deferred technique ports
(SJ-KVaRN scheduling tricks; tiered-KV engagement policy), both gated on stage-4
evidence. No kernel ports. No pack conversions. Next stage: (4) box validation by Ash
of the stage-1 two-lane launcher; the llamAmpere 3080 row is the yardstick.
