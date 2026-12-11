# Stage 2 audit: azjhf-dev/hipfire gfx1100 kernels vs Strata's HIP backend

Status: source audit only, nothing compiled or run. Both sides pinned: Strata v0.2.29
(our branch mixed-arena-3080-7900xtx), hipfire v0.4.8 (branch daisyrose-128k-dflash-gfx1100,
upstream warpfront/hipfire c1061ff00).

## The wall: quant wire formats are disjoint

hipfire kernels are compiled against hipfire's own pack layouts and nothing else:

- hipfire weight families (docs/QUANTIZATION.md): HFQ (INT asym G256), MQ/MagnumQuant
  (offline FWHT-256 baked into weights, G256), HFP/MFP (E2M1 FP4), PARO, Q8F16.
- Strata q4_lite consumes GGUF-family packs (ISTA GSQ-RCO IQ3_XXS etc. via iq_pack.py).

Every hipfire MoE kernel assumes its nibble order, FWHT rotation and G256 scale placement.
There is no drop-in kernel reuse without converting packs OR porting kernel code to read
GGUF layouts. Kernels tie to their quant formats - confirmed structurally, not just by name.

## What hipfire actually has for gfx1100

- MoE expert GEMV (the strong part): `mq_i4_moe_gemv_pm_gfx1100` (mq2i4/mq4sym,
  r256_gate_up + r128_down) ships with a full ISA audit (`kernels/mq_i4_moe_gemv_pm_gfx1100.audit.md`):
  pure VALU, ZERO WMMA/SWMMAC, VOPD-bank-pairable, no spills, wave32. `e8p_i4_moe_gemv_pm_gfx1100`
  has contract JSONs (require_wave32, sgpr_max 96, 1536 B LDS). Plus `qwen4_moe_iu4_sym_pm_gfx1100`,
  `qwen4_lane_rows_pm_gfx1100`, `qwen4_slab_union_plan_t8_pm_gfx1100` (expert planning).
- Kernels ship as precompiled .co/.hxaco + contract/cert/proof JSON, consumed by hipfire's
  Rust rdna-compute dispatcher. There is no C ABI to link against; consuming them from
  Strata means hipModuleLoad + a dispatch shim honoring the contract JSONs.
- Attention: the Qwen4 attention kernels are gfx1151/gfx1201-only (qwen4_lwmma_tile,
  lane_wmma_multi, fa_prefill). The fast split-KV FA2 FP8 DFlash verifier is gfx1201-only
  (`HIPFIRE_GFX12_FA2_SPLIT_VERIFY_FP8`); hipfire's own DaisyRose doc says porting it to
  gfx1100 "is the real engine work". So on gfx1100 attention, hipfire has NOTHING to offer.

## What Strata already has for gfx1100

- `engine/src/q4lite/q4_gdn_wmma_g11.inc` - WMMA attention tuned for gfx11 (RDNA3) already.
- `engine/src/kernels/hip/hip_unsloth_dp4a.cu` / `hip_unsloth_wmma.cu` - GGUF-quant
  decode kernels (unsloth-derived), the IQ3_XXS path.
- `engine/src/prefill/moe_fused_iq.cu` - fused IQ-quant MoE prefill.

Verdict per subsystem: attention - Strata ahead, port nothing. MoE expert GEMV - hipfire
has audited/certed gfx1100 kernels where Strata has generic ones; this is the only real
port candidate. KV/paging - disjoint designs, skip.

## Port options for the MoE GEMV (cost order)

1. TECHNIQUE PORT (cheap, recommended first): rewrite Strata's expert GEMV following the
   hipfire audit's structure (pure-VALU, VOPD-friendly, no WMMA on gfx1100, wave32) while
   keeping GGUF/IQ layouts. No pack conversion, no shim layer. The audit file documents the
   hot loops well enough to imitate.
2. PACK CONVERSION + .co SHIM (expensive): convert Qwen4-35B GSQ-RCO packs to hipfire MQ
   layout (offline FWHT-256 via hipfire-quantize, quant-quality re-validation needed - Ash
   cares about quant quality), then hipModuleLoad the .co with a contract-JSON dispatcher.
   Buys the certed kernels at the cost of a second pack pipeline.

## Decision

Stage 2 conclusion: audit done, no code ported yet. The only candidate worth porting is the
gfx1100 MoE expert GEMV, and option 1 (technique port) is the right first move - scheduled
for a later weekly session, AFTER M1 (MI50) validation, since M1 is the active hardware.
Stage 3 (llamAmpere sm_86 vs CUDA backend) is independent and can run in parallel.
