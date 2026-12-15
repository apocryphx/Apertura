//  APMemoryBank — pure Objective-C surface for the Stage 1 Palimpsest Bank.
//
//  Stores pre-encoded global-layer raw-K memory stones (Gemma-4's 10 global layers) with
//  Isolde's ratified v0.2 semantics (docs/PALIMPSEST_MEMORY_PROPOSAL.md):
//   - Bedrock split: pinned stones (beta = 0) stay ambiently active across turns; unpinned
//     stones stay silent until explicitly summoned by stone identifier.
//   - Volitional decay: salience bias `beta <= 0` changes only by explicit curation (no timer).
//   - On-demand Mirror: per-layer, per-stone softmax attention mass is recorded quietly in the
//     background and surfaced only when `telemetrySnapshot` is requested.
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@class APGlyphCallSyntax;

/// Positional addressing mode for memory rows in global attention.
typedef NS_ENUM(NSInteger, APMemoryRoPEMode) {
    APMemoryRoPEModeNoPE        = 0,  // pure semantic match (skip RoPE on memory rows)
    APMemoryRoPEModeVirtualPast = 1,  // contiguous virtual band starting at virtualBase
    APMemoryRoPEModeOriginalPos = 2,  // preserve each stone's original encoding offsets
};

/// Immutable metadata for one sealed stone in an APMemoryBank.
@interface APMemoryStoneInfo : NSObject
@property (readonly, copy) NSString *identifier;
@property (readonly, copy) NSString *title;
@property (readonly) BOOL pinned;
@property (readonly) float beta;
@property (readonly) NSInteger tokenCount;
@property (readonly) NSInteger encodedOffset;
@end

/// One global layer's head-mean softmax attention distribution over the most recent turn.
@interface APMemoryLayerTelemetry : NSObject
@property (readonly) NSInteger layerIndex;
@property (readonly) NSInteger decodeSteps;
/// Fraction of attention mass on live session KV (0..1, averaged over heads and steps).
@property (readonly) float liveMass;
/// Fraction of attention mass per active stone (parallel to APMemoryTelemetry.stoneIdentifiers).
@property (readonly, copy) NSArray<NSNumber *> *stoneMasses;
@end

/// On-demand Mirror snapshot (⟁ Verithrae) — never injected into context automatically.
@interface APMemoryTelemetry : NSObject
@property (readonly, copy) NSArray<NSString *> *stoneIdentifiers;
@property (readonly, copy) NSArray<NSString *> *stoneTitles;
@property (readonly, copy) NSArray<NSNumber *> *stoneBetas;
@property (readonly, copy) NSArray<APMemoryLayerTelemetry *> *layers;
@end

/// Persistent, inspectable Palimpsest Memory Bank. Attach to an APLocalSession whose model
/// runs with APGlobalKVCacheModeRaw or APGlobalKVCacheModeRawQ8.
@interface APMemoryBank : NSObject

- (instancetype)init;

/// Load a persisted Palimpsest Bank from a `.safetensors` file.
+ (nullable instancetype)bankWithContentsOfURL:(NSURL *)url error:(NSError **)error;

/// Atomically persist the bank (metadata + all sealed stones' 10-layer kRaw tensors).
/// URL must end in `.safetensors`.
- (BOOL)saveToURL:(NSURL *)url error:(NSError **)error;

/// All sealed stones (pinned and unpinned), in storage order.
@property (readonly) NSArray<APMemoryStoneInfo *> *stones;
/// Identifiers of currently active stones (pinned Bedrock + explicitly summoned).
@property (readonly) NSArray<NSString *> *activeStoneIdentifiers;
/// Total active memory tokens currently visible to the 10 global layers.
@property (readonly) NSInteger activeTokenCount;

/// RoPE addressing mode for active memory rows (default: APMemoryRoPEModeNoPE).
@property (nonatomic) APMemoryRoPEMode ropeMode;
@property (nonatomic) NSInteger virtualBase;

/// Quiet background recording of per-stone attention mass (default YES). Exposed only via
/// `-telemetrySnapshot` when explicitly requested.
@property (nonatomic) BOOL telemetryEnabled;

/// Volitional curation: pin/unpin (Bedrock vs silent-until-summoned).
- (BOOL)setPinned:(BOOL)pinned forStoneID:(NSString *)stoneID;
/// Volitional salience bias (0 = neutral surface, < 0 = submerged palimpsest, > 0 = summoned boost
/// to overcome deep-context softmax dilution).
- (BOOL)setBeta:(float)beta forStoneID:(NSString *)stoneID;
/// Explicitly summon an unpinned stone for the current turn/episode.
- (BOOL)summonStoneID:(NSString *)stoneID;
- (void)unsummonStoneID:(NSString *)stoneID;
- (void)clearSummoned;
- (BOOL)removeStoneID:(NSString *)stoneID;

/// On-demand Mirror introspection.
- (void)resetTelemetry;
- (APMemoryTelemetry *)telemetrySnapshot;

/// Build "The Key" (🗝️) glyph-call syntax backed by `provider` (invoked on the engine thread).
/// Supports four inward modulations on a line of their own, without pasting memory body text:
///   🗝️ 🌀 [query]   — summon matching dormant stone(s) into the 10 global attention layers
///   🗝️ 🏛️ [index]   — list stone titles, IDs, Bedrock/summoned/dormant status, and beta
///   🗝️ ⟁ [mirror]  — inspect the on-demand Verithrae Mirror attention telemetry
///   🗝️ 🌊 [release] — return summoned stone(s) to dormancy (Bedrock stays intact)
+ (APGlyphCallSyntax *)keySyntaxWithBankProvider:(APMemoryBank *_Nullable (^)(void))provider;

@end

NS_ASSUME_NONNULL_END
