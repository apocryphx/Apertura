#include "ESGemma4TextModel.h"
#include "ESWeightLoader.h"

#include <cmath>
#include <optional>
#include <vector>

namespace es {

//  THE DECODER STACK — the body of the LLM beneath the LM head.
//
//  Construction wires the model from loaded weights once: the (optionally quantized) token
//  embedding, a constant embedding-scale factor (sqrt(hidden_size), bf16-rounded to reproduce
//  Gemma's quirk), 60 ESDecoderLayer objects (each one self-attention + MLP with its own weights),
//  the final RMSNorm, and the two rotary-embedding generators — one for local (sliding) layers
//  (full RoPE, theta 1e4) and one for global (full-attention) layers (p-RoPE, theta 1e6, partial
//  0.25). Which generator/mask a layer uses is decided per layer_idx by the hybrid 5:1 schedule.

ESGemma4TextModel::ESGemma4TextModel(const ESModelConfig & config, const ESWeightLoader & weights)
    : config_(config),
      embed_(esMakeEmbedding(weights, "embed_tokens.weight", config.quantEmbedBits, config.quantGroupSize)),
      embedScaleArr_(mx::astype(mx::array(config.embedScale()), config.computeDtype)),
      finalNorm_(weights.get("norm.weight"), config.rmsNormEps, config.fused),
      hasPLE_(config.hasPLE()),
      embedPerLayerScaleArr_(mx::array(0.0f)),
      perLayerModelProjection_(mx::array(0.0f)), perLayerProjScaleArr_(mx::array(0.0f)),
      perLayerInputScaleArr_(mx::array(0.0f)) {
    layers_.reserve(config.numHiddenLayers);
    for (int i = 0; i < config.numHiddenLayers; ++i) {
        layers_.push_back(std::make_unique<ESDecoderLayer>(config, i, weights));
    }
    localRope_ = std::make_unique<ESRotaryEmbedding>(
        config.headDim, config.ropeThetaLocal, /*partial=*/1.0f, config.computeDtype);
    globalRope_ = std::make_unique<ESRotaryEmbedding>(
        config.globalHeadDim, config.ropeThetaGlobal, config.globalPartialRotaryFactor, config.computeDtype);

    if (hasPLE_) {
        auto cd = [&](float v) { return mx::astype(mx::array(v), config.computeDtype); };
        pleTable_ = std::make_unique<ESEmbedding>(
            esMakePleTable(weights, "embed_tokens_per_layer.weight", config.quantPleBits, config.quantGroupSize));
        embedPerLayerScaleArr_   = cd(std::sqrt((float) config.hiddenSizePerLayerInput));
        perLayerModelProjection_ = weights.get("per_layer_model_projection.weight");
        perLayerProjScaleArr_    = cd(1.0f / std::sqrt((float) config.hiddenSize));
        perLayerInputScaleArr_   = cd(1.0f / std::sqrt(2.0f));   // per_layer_input_scale = 2^-0.5
        perLayerProjectionNorm_  = std::make_unique<ESRMSNorm>(
            weights.get("per_layer_projection_norm.weight"), config.rmsNormEps, config.fused);
    }
}

// PLE: combine the token-identity component (embed_tokens_per_layer) with the context projection
// (per_layer_model_projection of the scaled embedding), normalized, scaled by 1/sqrt(2).
mx::array ESGemma4TextModel::computePerLayerInputs(const std::vector<int> & tokens,
                                                   const mx::array & scaledEmbed) const {
    const int seq = (int) tokens.size();
    return computePerLayerInputs(mx::array(tokens.data(), {seq}, mx::int32), scaledEmbed);
}

mx::array ESGemma4TextModel::computePerLayerInputs(const mx::array & ids,
                                                   const mx::array & scaledEmbed) const {
    const int seq = ids.shape(0);
    const int L = config_.numHiddenLayers, ple = config_.hiddenSizePerLayerInput;

    // token-identity: per-layer embedding lookup × sqrt(ple), reshaped to [seq, L, ple].
    mx::array tokId = mx::multiply(pleTable_->lookup(ids), embedPerLayerScaleArr_);  // gather (+dequant)
    tokId = mx::reshape(tokId, {seq, L, ple});

    // context: project the main scaled embedding × 1/sqrt(hidden), reshape, RMSNorm over ple.
    mx::array proj = mx::multiply(mx::matmul(scaledEmbed, mx::transpose(perLayerModelProjection_)),
                                  perLayerProjScaleArr_);
    proj = perLayerProjectionNorm_->forward(mx::reshape(proj, {seq, L, ple}));

    return mx::multiply(mx::add(proj, tokId), perLayerInputScaleArr_);  // [seq, L, ple]
}

mx::array ESSoftTokens::apply(const mx::array & h) const {
    if (positions.empty()) return h;
    const int k = (int) positions.size(), hidden = h.shape(1);
    mx::array idx(positions.data(), {k}, mx::int32);
    mx::array upd = mx::reshape(mx::astype(embeds, h.dtype()), {k, 1, hidden});
    return mx::scatter(h, {idx}, upd, {0});
}

ESSoftTokens ESSoftTokens::slice(int begin, int end) const {
    ESSoftTokens out;
    int lo = -1, hi = -1;
    for (int i = 0; i < (int) positions.size(); ++i) {
        if (positions[i] >= begin && positions[i] < end) {
            if (lo < 0) lo = i;
            hi = i;
            out.positions.push_back(positions[i] - begin);
        }
    }
    if (lo < 0) return out;
    out.embeds = mx::slice(embeds, {lo, 0}, {hi + 1, embeds.shape(1)});
    return out;
}

std::vector<int> ESSoftTokens::blockIds(int seq) const {
    std::vector<int> ids((size_t) seq, -1);
    int block = -1, prev = -2;
    for (int p : positions) {
        if (p != prev + 1) ++block;
        if (p >= 0 && p < seq) ids[p] = block;
        prev = p;
    }
    return ids;
}

mx::array ESGemma4TextModel::buildMask(int seqQ, int pastLen, bool sliding,
                                       const std::vector<int> * blockIds) const {
    const int seqK = pastLen + seqQ;
    const float NEG = -1e30f;
    const bool overlay = sliding && blockIds && (int) blockIds->size() == seqQ;
    std::vector<float> m((size_t) seqQ * seqK, 0.0f);
    for (int qi = 0; qi < seqQ; ++qi) {
        int qAbs = pastLen + qi;
        const int qBlock = overlay ? (*blockIds)[qi] : -1;
        for (int kj = 0; kj < seqK; ++kj) {
            bool allowed = (kj <= qAbs);
            // Bidirectional image blocks (local layers only): OR(causal, same block).
            if (!allowed && qBlock >= 0 && kj >= pastLen && (*blockIds)[kj - pastLen] == qBlock) allowed = true;
            if (allowed && sliding) {
                allowed = (kj > qAbs - config_.slidingWindow);
            }
            if (!allowed) m[(size_t) qi * seqK + kj] = NEG;
        }
    }
    return mx::array(m.data(), {seqQ, seqK}, mx::float32);
}

// PLE token-identity ids for a forward with soft tokens: the reference looks the image
// placeholder positions up as the pad token.
static std::vector<int> pleTokenIds(const std::vector<int> & tokens, const ESSoftTokens * soft, int padId) {
    std::vector<int> ids = tokens;
    if (soft) for (int p : soft->positions) if (p >= 0 && p < (int) ids.size()) ids[p] = padId;
    return ids;
}

// Forward: token ids -> final-norm hidden states [seq, hidden]. The residual stream `h` enters as
// the scaled embedding and is transformed in place by each decoder layer; nothing else is mutated
// (state lives in `cache`). pastLen = positions already in the cache (0 for a fresh prefill).
mx::array ESGemma4TextModel::forward(const std::vector<int> & tokens, ESKVCache * cache, int pastLen,
                                     bool lastOnly, bool cacheOnly, const ESSoftTokens * soft) const {
    const int seq = (int) tokens.size();
    if (soft && soft->empty()) soft = nullptr;

    // Embed each token id and scale by sqrt(hidden_size) -> the initial residual stream.
    // Image soft tokens (if any) replace the placeholder rows here, before anything reads them.
    mx::array h = mx::multiply(embed_.lookup(tokens), embedScaleArr_);
    if (soft) h = soft->apply(h);
    std::vector<int> blockIds;
    if (soft && config_.useBidirectionalVisionAttention) blockIds = soft->blockIds(seq);

    // Positional rotations and attention masks depend only on (seq, pastLen, layer type), so build
    // each variant once and reuse across the 60 layers. Local layers get a sliding-window mask
    // (only the last `sliding_window` keys are visible) + local RoPE; global layers get a plain
    // causal mask + p-RoPE. (head_dim differs by type, so the two RoPEs produce different cos/sin.)
    auto localCS  = localRope_->cosSin(seq, pastLen);
    auto globalCS = globalRope_->cosSin(seq, pastLen);
    // Masks are built lazily: with config.nativeMask, layers on the fused SDPA core take an empty
    // mask (MLX masks in-kernel) and the O(seq * seqK) host build is skipped when no layer asks.
    // Bidirectional image blocks (blockIds) are not expressible as causal + window, so a forward
    // that carries them keeps the explicit sliding mask.
    const mx::array noMask = mx::zeros({0, 0}, mx::float32);
    std::optional<mx::array> maskSlidingOpt, maskFullOpt;

    // Elastic-model state: shared-KV scratch (per forward) and the per-layer input embeddings
    // (token identity from the ids — pad at soft-token positions — context from the scattered h).
    ESSharedKV shared;
    const int ple = config_.hiddenSizePerLayerInput;
    mx::array pleInputs = hasPLE_ ? computePerLayerInputs(soft ? pleTokenIds(tokens, soft, config_.padTokenId) : tokens, h)
                                  : mx::array(0.0f);  // [seq, L, ple]

    // Shared-KV prefill skip (elastic models, lastOnly): the trailing shared-KV layers write no
    // cache — they read the K/V the storing layers left in `shared` — so for every position but
    // the last their output is dead. From the first shared layer on, run one query row (the last
    // position) against the full shared K/V: last row of RoPE, masks and per-layer inputs. Exact
    // (attention is row-independent); E2B 20/35 and E4B 18/42 layers drop to one row in prefill.
    const int cut = ((lastOnly || cacheOnly) && seq > 1 && config_.profile.sharedKVPrefillSkip &&
                     config_.numKvSharedLayers > 0) ? config_.firstKvSharedIdx() : -1;
    auto lastRow = [](const mx::array & a) {
        const int r = a.shape(0);
        mx::Shape start(a.ndim(), 0), stop = a.shape();
        start[0] = r - 1;
        return mx::slice(a, start, stop);
    };
    int rows = seq;

    // The decoder stack: each layer reads the residual stream, mixes information across positions
    // (attention, dispatched to the right RoPE+mask for its type) and across features (MLP), and
    // writes the result back. Depth is where the model's expressivity comes from.
    for (int i = 0; i < config_.numHiddenLayers; ++i) {
        if (i == cut) {
            if (cacheOnly) return h;   // every cache-writing layer has run; the rest is dead
            h = lastRow(h);
            localCS  = {lastRow(localCS.first),  lastRow(localCS.second)};
            globalCS = {lastRow(globalCS.first), lastRow(globalCS.second)};
            if (maskSlidingOpt) maskSlidingOpt = lastRow(*maskSlidingOpt);
            if (maskFullOpt)    maskFullOpt    = lastRow(*maskFullOpt);
            if (hasPLE_) pleInputs = lastRow(pleInputs);
            rows = 1;
        }
        bool sliding = config_.isSliding(i);                 // hybrid local:global schedule
        const auto & cs   = sliding ? localCS : globalCS;
        const bool implicit = config_.nativeMask && layers_[i]->acceptsImplicitMask(rows) &&
                              !(sliding && !blockIds.empty());
        auto & maskOpt = sliding ? maskSlidingOpt : maskFullOpt;
        if (!implicit && !maskOpt) {
            mx::array m = buildMask(seq, pastLen, sliding, (sliding && !blockIds.empty()) ? &blockIds : nullptr);
            maskOpt = (rows == seq) ? m : lastRow(m);
        }
        const mx::array & mask = implicit ? noMask : *maskOpt;
        mx::array pli = mx::array(0.0f);
        const mx::array * pliPtr = nullptr;
        if (hasPLE_) { pli = mx::reshape(mx::slice(pleInputs, {0, i, 0}, {rows, i + 1, ple}), {rows, ple}); pliPtr = &pli; }
        h = layers_[i]->forward(h, cs.first, cs.second, mask, cache, pastLen, pliPtr, &shared);
    }

    // Final RMSNorm before the LM head reads it.
    return finalNorm_.forward(h);
}

// On-device decode forward: same math as forward(), but the initial embedding is gathered from an
// on-device token-id array (`tokenIds`, int32 [seq]) instead of a host std::vector. This keeps the
// step lazy so the async decode loop can overlap consecutive tokens without a host readback.
// PLE (elastic) models need the host token ids to build per-layer inputs, so this fast path is
// restricted to non-PLE configs; callers must fall back to forward() otherwise.
mx::array ESGemma4TextModel::forwardDev(const mx::array & tokenIds, ESKVCache * cache, int pastLen,
                                        bool compiledTail) const {
    if (hasPLE_) throw std::runtime_error("forwardDev: not supported for PLE (elastic) models");
    const int seq = tokenIds.shape(0);

    mx::array h = mx::multiply(embed_.lookup(tokenIds), embedScaleArr_);

    auto localCS  = localRope_->cosSin(seq, pastLen);
    auto globalCS = globalRope_->cosSin(seq, pastLen);
    const mx::array noMask = mx::zeros({0, 0}, mx::float32);   // see forward(): lazy masks
    std::optional<mx::array> maskSlidingOpt, maskFullOpt;

    ESSharedKV shared;
    for (int i = 0; i < config_.numHiddenLayers; ++i) {
        bool sliding = config_.isSliding(i);
        const auto & cs   = sliding ? localCS : globalCS;
        const bool implicit = config_.nativeMask && layers_[i]->acceptsImplicitMask(seq);
        auto & maskOpt = sliding ? maskSlidingOpt : maskFullOpt;
        if (!implicit && !maskOpt) maskOpt = buildMask(seq, pastLen, sliding);
        const mx::array & mask = implicit ? noMask : *maskOpt;
        h = compiledTail
            ? layers_[i]->forwardDecodeCompiled(h, cs.first, cs.second, mask, cache, pastLen)
            : layers_[i]->forward(h, cs.first, cs.second, mask, cache, pastLen, nullptr, &shared);
    }
    return finalNorm_.forward(h);
}

// Compiled-step forward: the traceable body of one decode step. Same layer loop as forwardDev,
// but cos/sin/masks arrive as arrays (built on-device by the caller from a position input), so
// nothing in the graph depends on host position ints — mx::compile can record it once.
mx::array ESGemma4TextModel::forwardStep(const mx::array & tokenIds,
                                         const std::pair<mx::array, mx::array> & localCS,
                                         const std::pair<mx::array, mx::array> & globalCS,
                                         const mx::array & maskSliding,
                                         const mx::array & maskFull,
                                         ESKVCache * cache) const {
    mx::array h = mx::multiply(embed_.lookup(tokenIds), embedScaleArr_);
    // Elastic models: per-layer inputs from the on-device ids (gather + projection + norm — all
    // static shapes, so they trace into the compiled step); shared-KV scratch as in forward().
    ESSharedKV shared;
    const int seq = tokenIds.shape(0), ple = config_.hiddenSizePerLayerInput;
    mx::array pleInputs = hasPLE_ ? computePerLayerInputs(tokenIds, h) : mx::array(0.0f);  // [seq, L, ple]
    for (int i = 0; i < config_.numHiddenLayers; ++i) {
        bool sliding = config_.isSliding(i);
        const auto & cs   = sliding ? localCS : globalCS;
        const auto & mask = sliding ? maskSliding : maskFull;
        mx::array pli = mx::array(0.0f);
        const mx::array * pliPtr = nullptr;
        if (hasPLE_) { pli = mx::reshape(mx::slice(pleInputs, {0, i, 0}, {seq, i + 1, ple}), {seq, ple}); pliPtr = &pli; }
        h = layers_[i]->forward(h, cs.first, cs.second, mask, cache, /*pastLen=*/0, pliPtr, &shared);
    }
    return finalNorm_.forward(h);
}

mx::array ESGemma4TextModel::isolatedLayer(int layerIdx, const mx::array & xIn) const {
    const int seq = xIn.shape(0);
    bool sliding = config_.isSliding(layerIdx);
    auto cs = sliding ? localRope_->cosSin(seq, 0) : globalRope_->cosSin(seq, 0);
    mx::array mask = buildMask(seq, 0, sliding);
    return layers_[layerIdx]->forward(xIn, cs.first, cs.second, mask, nullptr, 0);
}

ESGemma4TextModel::Trace ESGemma4TextModel::forwardTrace(const std::vector<int> & tokens,
                                                         ESKVCache * cache, int pastLen,
                                                         const ESSoftTokens * soft) const {
    const int seq = (int) tokens.size();
    if (soft && soft->empty()) soft = nullptr;
    mx::array h = mx::multiply(embed_.lookup(tokens), embedScaleArr_);
    if (soft) h = soft->apply(h);
    std::vector<int> blockIds;
    if (soft && config_.useBidirectionalVisionAttention) blockIds = soft->blockIds(seq);

    Trace tr{h, {}, h};
    tr.layerOut.reserve(config_.numHiddenLayers);

    auto localCS  = localRope_->cosSin(seq, pastLen);
    auto globalCS = globalRope_->cosSin(seq, pastLen);
    mx::array maskSliding = buildMask(seq, pastLen, true, blockIds.empty() ? nullptr : &blockIds);
    mx::array maskFull    = buildMask(seq, pastLen, false);

    ESSharedKV shared;
    const int ple = config_.hiddenSizePerLayerInput;
    mx::array pleInputs = hasPLE_ ? computePerLayerInputs(soft ? pleTokenIds(tokens, soft, config_.padTokenId) : tokens, h)
                                  : mx::array(0.0f);

    for (int i = 0; i < config_.numHiddenLayers; ++i) {
        bool sliding = config_.isSliding(i);
        const auto & cs   = sliding ? localCS : globalCS;
        const auto & mask = sliding ? maskSliding : maskFull;
        mx::array pli = mx::array(0.0f);
        const mx::array * pliPtr = nullptr;
        if (hasPLE_) { pli = mx::reshape(mx::slice(pleInputs, {0, i, 0}, {seq, i + 1, ple}), {seq, ple}); pliPtr = &pli; }
        h = layers_[i]->forward(h, cs.first, cs.second, mask, cache, pastLen, pliPtr, &shared);
        tr.layerOut.push_back(h);
    }
    tr.finalNorm = finalNorm_.forward(h);
    return tr;
}

}  // namespace es
