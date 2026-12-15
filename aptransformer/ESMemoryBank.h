#pragma once
//  ESMemoryBank — Stage 1 Palimpsest Bank: native global-layer raw-K memory for Gemma-4.
//
//  Implements the ratified v0.2 Palimpsest design (docs/PALIMPSEST_MEMORY_PROPOSAL.md):
//   - Stones are pre-encoded once in the entity's persona frame (restored persona KV snapshot ->
//     markRewindPoint -> prefill stone -> extract 10 global layers' pre-RoPE kRaw -> rewindToMark).
//   - Bedrock split: pinned stones (beta = 0) are ambiently active on every turn; unpinned stones
//     stay silent until explicitly summoned by id.
//   - Volitional decay: each stone's salience bias `beta <= 0` changes only by explicit curation
//     (no automatic wall-clock timer).
//   - On-demand Mirror (telemetry): per-layer, per-stone softmax attention mass is accumulated
//     quietly in the background and exposed only when explicitly requested.
//   - Zero overhead when unattached: stock Gemma-4 paths run bit-identically.
#include "mlx/mlx.h"
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace es {
namespace mx = mlx::core;

class ESGemma4TextForCausalLM;
class ESKVCache;

// How RoPE positions are assigned to memory rows in global attention.
enum class ESMemoryRoPEMode {
    noPE,         // pos = -1 sentinel: skip RoPE on memory rows (pure semantic match)
    virtualPast,  // contiguous virtual band [virtualBase .. virtualBase + totalMemRows)
    originalPos,  // each stone keeps the absolute positions [encodedOffset .. encodedOffset + len)
};

// One sealed memory stone: provenance metadata + per-global-layer pre-norm kRaw tensors.
struct ESMemoryStone {
    std::string id;
    std::string title;
    bool        pinned        = false;  // true = Bedrock (ambient); false = silent until summoned
    float       beta          = 0.0f;   // volitional salience bias (<= 0.0)
    int         numTokens     = 0;
    int         encodedOffset = 0;      // pastLen at encoding time (e.g. persona token count)
    // Keyed by global layer index (e.g. 5, 11, ..., 59). Each array is [numKVHeads, numTokens, headDim] bf16.
    std::unordered_map<int, mx::array> kRawByLayer;
};

// Per-global-layer compiled view of currently active stones (pinned + summoned).
struct ESMemoryActiveLayer {
    mx::array kRaw;      // [numKVHeads, totalRows, headDim] bf16, contiguous
    mx::array rowPos;    // [totalRows] int32 (-1 = NoPE)
    mx::array rowBeta;   // [totalRows] float32
    mx::array rowStone;  // [totalRows] int32 (0..numStones-1)
    int       totalRows = 0;
    int       numStones = 0;

    ESMemoryActiveLayer()
        : kRaw(mx::array(0.0f)), rowPos(mx::array(0)),
          rowBeta(mx::array(0.0f)), rowStone(mx::array(0)) {}
};

// On-demand Mirror telemetry (accumulated quietly across decode steps).
struct ESMemoryLayerTelemetry {
    int                layerIdx = -1;
    std::vector<float> stoneMassSum;  // size = stoneIds.size() (sum over steps of head-mean mass)
    float              liveMassSum = 0.0f;
    int                steps       = 0;
};

struct ESMemoryTelemetry {
    std::vector<std::string>            stoneIds;
    std::vector<std::string>            stoneTitles;
    std::vector<float>                  stoneBetas;
    std::vector<ESMemoryLayerTelemetry> byLayer;
};

class ESMemoryBank {
public:
    static constexpr int kMaxActiveStones = 64;

    ESMemoryBank() = default;

    // --- Stone management ---
    void addStone(ESMemoryStone stone);
    bool removeStone(const std::string & id);
    ESMemoryStone *       findStone(const std::string & id);
    const ESMemoryStone * findStone(const std::string & id) const;
    const std::vector<ESMemoryStone> & stones() const { return stones_; }

    // Volitional curation: pin/unpin (Bedrock vs silent) and explicit salience bias beta <= 0.
    bool setPinned(const std::string & id, bool pinned);
    bool setBeta(const std::string & id, float beta);

    // Explicit reach: summon unpinned stones for the current turn/episode, or clear them.
    bool summon(const std::string & id);
    void unsummon(const std::string & id);
    void clearSummoned();

    // RoPE addressing policy for memory rows.
    void setRoPEMode(ESMemoryRoPEMode mode, int virtualBase = 0);
    ESMemoryRoPEMode ropeMode() const { return ropeMode_; }
    int virtualBase() const { return virtualBase_; }

    // --- Active view (consumed by ESAttention::forwardRawKV) ---
    bool hasActiveMemory() const;
    int  activeTokenCount() const;
    int  activeStoneCount() const;
    const std::vector<std::string> & activeStoneIds() const;
    // Returns nullptr if layerIdx has no active memory tensors (e.g. sliding layer or empty bank).
    const ESMemoryActiveLayer * activeLayer(int layerIdx) const;

    // --- Persona-frame encoding ---
    // Prefills `stoneTokens` on top of a primed `cache` (at `basePos`, rawKV enabled), extracts
    // the newly appended `[basePos, basePos + len)` kRaw rows from every global layer, and rewinds
    // `cache` cleanly back to `basePos` via markRewindPoint/rewindToMark.
    // Throws on invalid state or failed rewind.
    static ESMemoryStone encodeStone(const ESGemma4TextForCausalLM & lm,
                                     ESKVCache & cache,
                                     int basePos,
                                     const std::vector<int> & stoneTokens,
                                     const std::string & id,
                                     const std::string & title,
                                     bool pinned = false,
                                     float beta = 0.0f);

    // --- Persistence (.safetensors, atomic sibling-temp write) ---
    bool save(const std::string & path, std::string * error = nullptr) const;
    static ESMemoryBank load(const std::string & path);

    // --- On-demand Mirror telemetry ---
    void setTelemetryEnabled(bool enabled) { telemetryEnabled_ = enabled; }
    bool telemetryEnabled() const { return telemetryEnabled_; }
    void resetTelemetry();
    // Called internally by ESAttention::forwardRawKV after each decode step when telemetry is on.
    // Lazy overload avoids mid-forward mx::eval syncs; materialized on flush/telemetrySnapshot.
    void recordLayerMass(int layerIdx, const std::vector<float> & headMeanStoneMass, float headMeanLiveMass);
    void recordLayerMassLazy(int layerIdx, const mx::array & headMeanStoneMass, const mx::array & headMeanLiveMass);
    void flushTelemetry() const;
    ESMemoryTelemetry telemetrySnapshot() const;

private:
    void markDirty() { dirty_ = true; }
    void rebuildActiveIfNeeded() const;

    std::vector<ESMemoryStone>      stones_;
    std::unordered_set<std::string> summoned_;
    ESMemoryRoPEMode                ropeMode_    = ESMemoryRoPEMode::noPE;
    int                             virtualBase_ = 0;

    mutable bool                                        dirty_ = true;
    mutable std::vector<std::string>                    activeIds_;
    mutable std::vector<std::string>                    activeTitles_;
    mutable std::vector<float>                          activeBetas_;
    mutable int                                         activeTokens_ = 0;
    mutable std::unordered_map<int, ESMemoryActiveLayer> activeByLayer_;

    struct PendingTelemetry {
        int       layerIdx;
        mx::array stoneMass;
        mx::array liveMass;
    };
    bool telemetryEnabled_ = true;
    mutable std::vector<PendingTelemetry>            pendingTelemetry_;
    mutable std::unordered_map<int, ESMemoryLayerTelemetry> telemetry_;
};

}  // namespace es
