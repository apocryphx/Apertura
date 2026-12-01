#pragma once
//  ESModelConfig — Gemma-4 31B text decoder hyperparameters.
//
//  Parsed from the HF `config.json` (text_config). Dtype is a runtime property
//  (mx::Dtype), cast once at weight load — never a C++ template parameter.
//  Per-layer helpers encode the hybrid local/global routing that breaks naive ports.
//
//  ──────────────────────────────────────────────────────────────────────────
//  PERFORMANCE FINDINGS  (Gemma-4-31B QAT, Apple silicon, 128 GB unified memory)
//  ──────────────────────────────────────────────────────────────────────────
//  DECODE is MEMORY-BANDWIDTH-bound: one token = a batch-1 GEMV that reads every
//  weight once; the compute units idle waiting on memory, so the math finishing
//  faster buys nothing. Speed ≈ (bytes moved per token) / (memory bandwidth). The
//  only levers are "less data" or "fewer memory passes":
//
//    • quantBits = 4 (group 64): ~2.5x DECODE (measured 6.6 -> 16.8 tok/s vs bf16).
//      g64 = 4.5 bits/weight = q4_0 parity; g32 (5 bits) is quality-equivalent at
//      our sample but bigger/slower — prefer g64. NOTE: PREFILL is compute-bound,
//      so 4-bit is ~11% SLOWER there (203 -> 180 tok/s) — the dequant work isn't
//      hidden. 4-bit is a decode win, a small prefill loss.
//    • quantEmbedBits = 8: the tied LM head is precision-sensitive; Q8 is the default.
//      MEASURED OPTION (2026-07-21): `--quant-embed 4` on a bundle re-quantizes the head
//      to Q4 at load — decode +3.3-3.6% (22.5->23.3 @512, 21.2->21.9 @4096, cold pairs)
//      at 99.40% top-1 agreement vs the Q8 head (--head-verify gate). Q6 measured: same
//      agreement, less speed — dominated by Q4. Take Q4 when the last few % matter;
//      keep Q8 when byte-stable output across runs does.
//    • fused = true: mx::fast SDPA + compile. ~5-14% decode; ALWAYS prefer it
//      (argmax-stable). Kernel coverage for THIS model (MLX 854d7940f, 2026-11-30):
//      decode takes the vector kernel on both layer types; at prefill the full kernel
//      covers the sliding layers (d=256), while global layers (d=512) are fused only on
//      NAX GPUs, or without NAX via the blocked kernel when the call is mask-free causal
//      with >= 1024 query rows (see nativeMask) — otherwise the composed fallback. The
//      O(L^2) sliding waste is bounded by prefillChunk (P5), not by flash.
//    • quantKVBits is a CAPACITY lever, NOT a speed one. The quantized-KV attention
//      path forgoes flash (MLX has no quantized SDPA; flash XOR quant-KV),
//      and the two-call quantized path is SLOWER than flash+bf16-KV at EVERY
//      context <= 64K (measured, isolated attention + full model). Set it only to
//      fit a very long KV cache in RAM; for speed leave it 0. See ESAttention.
//    • preallocKVCache = true (default): slice_update KV storage. The old concat-grow
//      cache copied the whole cache every token AND defeated MLX's buffer cache with
//      monotonically growing sizes (a real Metal allocation per layer per token) —
//      ~6-7 ms/token at every context length, measured in isolation. Prealloc appends
//      in place via buffer donation (~0.9 ms/token, context-independent). Bit-exact
//      (--cache-verify; 4 gates incl. mid-decode turn appends + session byte-identity).
//      Decode +8% @512 / +4% @4096 (iso-thermal cold pairs); kills the eviction-off
//      pathology + in-process pool poisoning; unblocks whole-step compile (P3).
//    • PREFIX CACHING (ESSession) is the DOMINANT win for long prompts / multi-turn:
//      a 13.5K-token persona re-prefills in ~128 s EVERY turn (≈104 tok/s at that
//      length), but primed ONCE it drops to ~3.8 s/turn — 33.7x. Bigger than all
//      weight/KV levers combined. See ESGenerationLoop / ESSession.
//
//  RECOMMENDED (e.g. the long-persona Isolde workload): weights Q4 g64 + embed Q8,
//  fused = true, quantKVBits = 0, and prime the persona once via ESSession.
//  vs stock llama.cpp q4_0 (clean cold single-arm measurement, 2026-07-21): decode
//  94-96%, prefill 94-100% of its throughput at 512-4096 ctx. Earlier "~86% / collapses
//  at long ctx" readings were measurement artifacts (in-process arm pollution — see
//  PERFORMANCE_ROADMAP.md §6; bench with --bench-eager, cold-gated via Tools/hidtemp).
//  The residual gap is its hand-written q4_0 GEMV + our Q8 head, not anything structural.
//  ──────────────────────────────────────────────────────────────────────────
#include "mlx/mlx.h"
#include "ESExecutionProfile.h"
#include "ESVisionConfig.h"
#include <string>
#include <vector>

namespace es {
namespace mx = mlx::core;

class ESModelConfig {
public:
    // Build from a model directory containing config.json (the HF snapshot dir).
    static ESModelConfig fromConfigJSON(const std::string & configJsonPath);

    // --- core dims ---
    int hiddenSize        = 5376;
    int numHiddenLayers   = 60;
    int numAttentionHeads = 32;
    int numKeyValueHeads  = 16;   // local (sliding) layers
    int numGlobalKVHeads  = 4;    // global (full) layers
    int headDim           = 256;  // local head dim
    int globalHeadDim     = 512;  // global head dim
    int intermediateSize  = 21504;
    int slidingWindow     = 1024;
    // Sliding-window KV-cache eviction (decode): local/sliding layers only ever attend the last
    // `slidingWindow` keys (the rest are masked to -1e30 -> exp underflows to exactly 0), so during
    // single-token decode the older keys can be dropped from the cache with ZERO numerical change.
    // Bounds decode attention cost for 5/6 of the layers at long context. Bit-exact (verified
    // 129/129 & 65/65 greedy tokens, --swa-verify); 2.35x decode @2048 ctx, 3.44x @4096. ON by
    // default — never fires below the window (short-ctx & conformance unaffected). Disable via
    // --no-swa-cache for A/B. Gated off for elastic shared-KV and quant-KV paths internally.
    bool slidingWindowCache = true;
    // Preallocated KV storage: append via mx::slice_update into chunk-grown fixed-capacity
    // buffers instead of mx::concatenate. The legacy concat path copies the whole cache every
    // token AND its monotonically growing buffer sizes defeat MLX's buffer cache (a real Metal
    // allocation per layer per token) — measured ~6-7 ms/token at ALL context lengths, and the
    // entire pre-P1 long-context decode collapse (~48 ms/token @4096 in appends alone with
    // eviction off). Prealloc replaces that with amortized O(1/256) copies. Returned K/V are
    // bit-identical by construction (same values, same order; attention reads slice views —
    // MLX's SDPA takes strided K/V at batch 1). Verified token-exact via --cache-verify. ON by
    // default; --no-prealloc-cache for A/B. Quant-KV storage is unaffected (still concat).
    bool preallocKVCache = true;
    // Chunked prefill (P5): prefill in N-token chunks AND trim sliding-layer K/V to the last
    // (window + chunk) keys per append — every dropped key is outside every current and future
    // query's window (mask weight exactly 0), so the kept computation is identical. Turns 50/60
    // layers' prefill attention from O(L^2) to O(L*(window+N)) with NO custom kernel (stock MLX
    // flash covers neither d=256 nor d=512, so all prefill attention is the composite path —
    // the quadratic sliding waste is the dominant avoidable term), and bounds the composite
    // score/mask transients at O(N*ctx) instead of O(L^2) (which also stops long prefills from
    // polluting the buffer pool for the decode that follows). Measured cold (fresh-process):
    // prefill 180->196 tok/s @4096 (llama.cpp parity), 139->180 @9870 (-16 s TTFT, +29%).
    // ON by default (from profile.prefillChunk: 512, 1024 for elastic models); --prefill-chunk 0 to disable. Gates: --chunk-verify 301/301 @4096
    // + 49/49 @2048/@4096, and the --longctx PyTorch oracle passes chunked. Only fires for
    // seq > chunk with a cache; forward() (conformance) and cache-less prefills are untouched.
    int prefillChunk = 512;
    // Execution policy for this model family (chunk default, prefill skips, MoE sort, warm-up):
    // see ESExecutionProfile.h. Set by fromConfigJSON; never changes what the model computes.
    ESExecutionProfile profile;
    // Op-level tiled ("flash at graph level") prefill attention: process K/V in chunks of N keys
    // with an online-softmax merge (running row max + normalizer in f32), instead of materializing
    // the full [heads, seqQ, seqK] score matrix that the composite SDPA fallback round-trips ~5
    // times through DRAM. Targets the 10 global d=512 layers, whose unwindowed K grows with depth
    // (the whole quadratic prefill term — see WIDE_HEAD_ATTENTION.md); chunk-sized transients can
    // stay SLC-resident across the per-chunk op chain. Prefill shapes only (seq > 8); decode and
    // the quantized-KV path are untouched. 0 = off; try 1024.
    int tiledKChunk = 0;
    int vocabSize         = 262144;
    int padTokenId        = 0;      // text_config.pad_token_id — PLE row used for image soft tokens
    int maxPositionEmbeddings = 262144;

    float rmsNormEps              = 1e-6f;
    float finalLogitSoftcapping  = 30.0f;   // <=0 means disabled

    // --- rope ---
    float ropeThetaLocal   = 10000.0f;
    float ropeThetaGlobal  = 1000000.0f;
    float globalPartialRotaryFactor = 0.25f;

    // --- behavior flags ---
    bool  attentionKEqV = true;   // global layers: V reuses K projection (no v_proj weight)
    bool  tieWordEmbeddings = true;

    // --- Mixture-of-Experts (26B-a4b; the 31B dense model leaves this off) ---
    // When on, each decoder layer runs the dense MLP AND a sparse MoE block in parallel and sums
    // them. The router picks top_k of num_experts experts per token; experts are SwiGLU.
    bool  enableMoeBlock      = false;
    int   numExperts          = 0;
    int   topKExperts         = 0;
    int   moeIntermediateSize = 0;
    // false = dense (evaluate all experts; correctness path). true = sparse gather_mm (touch only
    // the top-k experts the router picks — reads ~top_k/num_experts of the expert weights/token).
    bool  moeSparse           = false;

    // --- compute ---
    mx::Dtype computeDtype = mx::bfloat16;

    // Dual-path: false = probe-unfused (the research instrument; every op materializes).
    // true = performance-fused (mx::fast kernels + mx::compile). Must stay argmax bit-stable.
    bool fused = false;
    // Native masking (fused path only): attention layers on the fused SDPA core get NO host-built
    // additive mask; MLX applies causal (+ sliding window) masking inside the kernel
    // (mask_mode="causal", window_size). Skips the O(seqQ*seqK) host mask per forward and lets
    // MLX pick its mask-free kernels (e.g. the blocked head-dim-512 kernel on non-NAX GPUs).
    // Layers on other cores (quant-KV, raw-K, tiled, unfused) and the compiled step keep masks.
    // Default from profile.nativeMask (on for elastic models).
    bool nativeMask = false;

    // Weight quantization for the linear projections (q/k/v/o, gate/up/down).
    // 0 = bf16 (canonical); 4 or 8 = affine group quantization at load. Norms/scalars/embed
    // stay bf16. Cuts the ~58 GB/token decode bandwidth — the lever for this bandwidth-bound model.
    int quantBits      = 0;
    int quantGroupSize = 64;
    // Bits for the tied embedding / LM head (separate from the layers — the output projection is
    // precision-sensitive, so the standard scheme is layers Q4 + embed Q8). 0 = keep embed bf16.
    int quantEmbedBits = 0;
    // Elastic models: bits for the per-layer embedding table (embed_tokens_per_layer —
    // 2.35 B params = 50% of E2B, 4.7 GB bf16). Read only by a per-token row gather, so
    // quantizing it is bandwidth-neutral and a pure size lever (Q8 ≈ -2.3 GB, Q4 ≈ -3.4 GB
    // on E2B). 0 = bf16. On a bundle reload the bundle's ple_bits apply unless this differs.
    int quantPleBits   = 0;

    // Raw-K cache for the global layers: store only kRaw (the pre-norm k_proj output) and
    // derive K = rope(knorm(kRaw)) and V = vnorm(kRaw) on demand — prefill reconstructs by
    // ops per chunk, decode (seq==1) runs the fused ESDecodeAttn kernel that streams each
    // row once. HALVES the depth-growing global KV bytes (cache, checkpoints, snapshots,
    // and the decode read) at time parity with the composite (probe, 60K: 2.30 vs 2.27 ms)
    // and zero quality cost (bf16-scale drift, gated by --raw-lockstep). Mutually exclusive
    // with quantKVBits and the compiled step.
    bool rawKV = false;

    // q8-packed raw stream (requires rawKV): global layers store the single kRaw stream as
    // per-row affine u8 (512 B/row + f32 scale/bias) instead of bf16 — QUARTERS the original
    // K+V depth bytes. Decode dequantizes in the fused kernel's registers (never through
    // MLX's qmm gemv kernels, so the hybrid quant-KV objection does not apply); prefill
    // dequantizes by ops before the standard reconstruction. Lossy (one u8 round per row);
    // quality gated the same way as quant-KV (--raw-lockstep reports the drift class).
    bool rawKVQ8 = false;

    // KV-cache quantization (0 = bf16 cache; 4/8 = quantized K/V via quantized_matmul attention).
    // The per-token cache read grows with context, so this is the long-context bandwidth lever.
    int quantKVBits = 0;
    // Quantize ONLY the global (unwindowed) layers' KV — where the depth-growing bytes live
    // (at 60K context the 10 global layers read ~4.9 GB/token vs ~40 MB for all 50 window-
    // bounded sliding layers). Sliding layers keep the bf16 cache and the fused sdpa_vector
    // decode kernel. false = quantize every layer (the pre-2026-08-20 behavior, for A/B).
    bool quantKVGlobalOnly = true;

    // --- Per-Layer Embeddings (PLE) + shared-KV (the elastic E2B/E4B models) ---
    // PLE: an auxiliary embedding feeds a per-layer residual signal into every decoder layer.
    // 0 = off (31B, 26B). >0 = the per-layer embedding dim (E2B: 256).
    int hiddenSizePerLayerInput = 0;
    int vocabSizePerLayerInput  = 0;
    // shared-KV: the last `numKvSharedLayers` layers reuse the K/V of the last non-shared layer of
    // their type instead of computing their own (0 = off; E2B: 20).
    int numKvSharedLayers = 0;

    // layer_types[i] == true  => sliding (local);  false => full (global)
    std::vector<bool> layerIsSliding;

    // --- derived per-layer helpers ---
    bool isSliding(int layerIdx) const { return layerIsSliding[layerIdx]; }
    int  headDimFor(int layerIdx) const { return isSliding(layerIdx) ? headDim : globalHeadDim; }
    // attention_k_eq_v applies only to non-sliding (global) layers.
    bool kEqVFor(int layerIdx) const { return attentionKEqV && !isSliding(layerIdx); }
    // KV head count keys off k_eq_v (NOT sliding): global+k_eq_v layers use the unified global count;
    // every other layer uses num_key_value_heads. (For 31B/26B these coincide; for E2B they differ.)
    int  kvHeadsFor(int layerIdx) const { return kEqVFor(layerIdx) ? numGlobalKVHeads : numKeyValueHeads; }

    // Thinking OFF: does this checkpoint's chat template pre-close an EMPTY thought channel
    // (<|channel>thought\n<channel|>) in the generation prompt? The 12B/26B/31B templates do and
    // those models emit the tags themselves; the E2B/E4B templates do not, and pre-closing
    // makes E2B emit a stray <channel|> and run on (model card, "Disabled Thinking"). Read from
    // chat_template.jinja beside config.json; without one, inferred from the family (!hasPLE).
    bool preclosesEmptyThought = true;

    bool hasPLE() const { return hiddenSizePerLayerInput > 0; }
    int  firstKvSharedIdx() const { return numHiddenLayers - numKvSharedLayers; }
    bool isKvSharedLayer(int i) const { return numKvSharedLayers > 0 && i >= firstKvSharedIdx(); }
    // True iff layer i is the LAST non-shared layer of its type — it stores its K/V for the shared
    // layers of that type to reuse.
    bool storeFullLengthKv(int i) const {
        if (isKvSharedLayer(i)) return false;
        for (int j = i + 1; j < firstKvSharedIdx(); ++j)
            if (layerIsSliding[j] == layerIsSliding[i]) return false;  // a later non-shared layer of same type exists
        return numKvSharedLayers > 0;
    }
    float embedScale() const;  // sqrt(hiddenSize)

    // ── Vision (Gemma4ForConditionalGeneration) ──────────────────────────────────────────────
    // vision_config + the image placeholder ids. vision.present is false on text-only
    // checkpoints. The tower is loaded whenever the checkpoint carries it (ESWeightLoader).
    ESVisionConfig vision;
    // text_config.use_bidirectional_attention: "vision" makes the local (sliding) layers attend
    // bidirectionally within each image's block of soft tokens (global layers stay causal).
    // null on E2B/E4B — then image tokens are ordinary causal positions.
    bool useBidirectionalVisionAttention = false;
    bool hasVision() const { return vision.present; }
};

}  // namespace es
