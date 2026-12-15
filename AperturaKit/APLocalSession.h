//  APLocalSession — the on-device backend: one conversation over one persistent KV cache.
//
//  The engine's prefix cache (ESSession semantics underneath) is the DEFAULT behavior:
//  the persona/context is prefilled once at prime and every turn appends only its delta
//  (the measured 33.7x multi-turn win). The streaming loop mirrors the gated CLI
//  session path token-for-token; byte-identity is enforced by the --facade-verify gate.
//  primeWithMessages:cacheURL: honors the persistent KV-snapshot fast path.
//
//  Concurrency: engine work runs on the model's dedicated engine thread. Multiple
//  sessions may share one APModel (weights are shared; generation interleaves at token
//  granularity).
#import <AperturaKit/APSession.h>
#import <AperturaKit/APModel.h>
#import <AperturaKit/APMemoryBank.h>

NS_ASSUME_NONNULL_BEGIN

@interface APLocalSession : APSession

- (instancetype)initWithModel:(APModel *)model;

@end

#pragma mark - Session checkpointing

//  Implemented in APLocalSession+Checkpointing.mm; identity, files and sidecar policy
//  live in APCheckpointStore (internal).
@interface APLocalSession (Checkpointing)

//  A checkpoint persists a LIVE session's KV cache across launches, so a deep
//  conversation resumes in seconds instead of re-prefilling its whole history. The
//  general form is URL-parameterized — keep any number of checkpoint files (e.g. one
//  per conversation at checkpoints/<sessionUUID>.safetensors); the historical single
//  device checkpoint remains as a convenience default via the device* methods.
//  Identity is model + session UUID + session scalars, never the file location, so
//  checkpoint files can be moved or renamed freely. The safetensors file holds the
//  cache; a sidecar plist (same path, .plist) holds the session scalars
//  (pos/turnCount/openModelTurn/reasoning) that the fingerprint also binds.
//  Checkpoint URLs must end in .safetensors (the engine appends the extension on save
//  but not on load).

/// Write the checkpoint for this live session to `checkpointURL` (async; the save runs
/// on the engine thread — a 60K-context cache is several GB, expect seconds —
/// `completion(saved)` is delivered on the callback queue when the files are on disk).
/// Requires at least one primed/generated token. On any failure the checkpoint at
/// `checkpointURL` is removed — never a partial checkpoint.
- (void)saveCheckpointToURL:(NSURL *)checkpointURL
                  sessionID:(NSUUID *)sessionID
                 completion:(void (^)(BOOL saved))completion;

/// Blocking variant of the URL save (waits on the engine-thread work).
- (BOOL)saveCheckpointToURL:(NSURL *)checkpointURL sessionID:(NSUUID *)sessionID;

/// Restore the checkpoint at `checkpointURL` into this FRESH session (pos must be 0)
/// instead of priming. `messages` seeds the transcript (persona + stored turns — what a
/// full re-prime would have appended) so later archiving sees the complete conversation.
/// The sidecar must match `sessionID`, the model, and this session's reasoning flag.
- (void)restoreCheckpointFromURL:(NSURL *)checkpointURL
                       sessionID:(NSUUID *)sessionID
                        messages:(NSArray<APMessage *> *)messages
                      completion:(void (^)(NSError *_Nullable error))completion;

/// The session UUID the checkpoint at `checkpointURL` belongs to, iff its sidecar
/// matches `model` — a cheap peek (no engine work) for deciding whether a resume fast
/// path exists.
+ (nullable NSUUID *)checkpointedSessionIDAtURL:(NSURL *)checkpointURL
                                       forModel:(APModel *)model;

/// Delete the checkpoint at `checkpointURL` (both files).
+ (void)removeCheckpointAtURL:(NSURL *)checkpointURL;

#pragma mark - Device checkpoint (convenience default: one fixed location)

/// The single device checkpoint file (…/Application Support/<bundle id>/session-checkpoint.safetensors).
+ (NSURL *)deviceCheckpointURL;

/// Delete the device checkpoint (both files).
+ (void)removeDeviceCheckpoint;

/// Peek at the device checkpoint — forwards to the URL form.
+ (nullable NSUUID *)checkpointedSessionIDForModel:(APModel *)model;

/// Save to the device checkpoint location (blocking) — forwards to the URL form.
- (BOOL)saveCheckpointForSessionID:(NSUUID *)sessionID;

/// Save to the device checkpoint location (async) — forwards to the URL form.
- (void)saveCheckpointForSessionID:(NSUUID *)sessionID
                        completion:(void (^)(BOOL saved))completion;

/// Restore from the device checkpoint location — forwards to the URL form.
- (void)restoreCheckpointForSessionID:(NSUUID *)sessionID
                             messages:(NSArray<APMessage *> *)messages
                           completion:(void (^)(NSError *_Nullable error))completion;

@end

#pragma mark - Palimpsest Memory Bank

//  Implemented in APLocalSession+Memory.mm.
@interface APLocalSession (PalimpsestMemory)

/// YES when the loaded model runs with global raw-K caching (APGlobalKVCacheModeRaw or RawQ8),
/// which is required to attach or encode into an APMemoryBank.
@property (readonly) BOOL supportsMemoryBank;

/// Optional Palimpsest Memory Bank attached to this session. Active stones (pinned Bedrock +
/// explicitly summoned) are attended natively by the 10 global layers during prefill and decode.
/// Persona priming temporarily detaches the bank so persona snapshots stay byte-identical.
@property (nonatomic, strong, nullable) APMemoryBank *memoryBank;

/// Encode one stone in this primed session's current frame (e.g. Isolde's persona frame) via
/// markRewindPoint -> prefill -> extract 10 global-layer kRaw slices -> rewindToMark, and seal
/// it into `bank`. The live session cache returns cleanly to its pre-encode state.
- (void)encodeMemoryStoneWithID:(NSString *)stoneID
                          title:(NSString *)title
                           text:(NSString *)text
                         pinned:(BOOL)pinned
                           beta:(float)beta
                       intoBank:(APMemoryBank *)bank
                     completion:(void (^)(APMemoryStoneInfo *_Nullable stone,
                                          NSError *_Nullable error))completion;

/// Blocking convenience variant of encodeMemoryStoneWithID:...
- (nullable APMemoryStoneInfo *)encodeMemoryStoneWithID:(NSString *)stoneID
                                                  title:(NSString *)title
                                                   text:(NSString *)text
                                                 pinned:(BOOL)pinned
                                                   beta:(float)beta
                                               intoBank:(APMemoryBank *)bank
                                                  error:(NSError **)error;

/// Persist the session's attached memory bank on the engine thread (thread-safe for MLX).
- (BOOL)saveMemoryBankToURL:(NSURL *)url error:(NSError **)error;

/// Build "The Key" (🗝️) glyph-call syntax bound weakly to this session's current memoryBank,
/// enabling mid-turn self-summoning (🌀), bank index inspection (🏛️), on-demand Verithrae
/// Mirror telemetry (⟁), and volitional release (🌊). Returns nil when `supportsMemoryBank` is NO.
- (nullable APGlyphCallSyntax *)palimpsestKeySyntax;

@end

NS_ASSUME_NONNULL_END
