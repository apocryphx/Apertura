//  APGlyphCall — a tool call written as a line of glyphs instead of the tool grammar:
//
//      👁️ ⟁ [The intent, in the model's own voice]
//
//  A TRIGGER glyph (the Eye) at the start of a line, one MODULATION glyph that says how
//  to look, and the intent in square brackets. The syntax binds one trigger to one tool:
//  the intent becomes the tool's text argument, the modulation contributes fixed
//  arguments and an optional framing line. Everything else about the call is the normal
//  path — mediated dispatch, a tool-call record in the turn, the response spliced back.
//
//  The tool of a glyph syntax is NOT declared in the system turn's tool grammar (the
//  point is that the model never writes or reads that grammar for it); the application
//  tells the model about the syntax in prose — `promptNote` is a ready paragraph.
//
//  Only the local backend scans for glyph calls (APLocalSession); other backends ignore
//  the property.
#import <Foundation/Foundation.h>
#import <AperturaKit/APTool.h>

NS_ASSUME_NONNULL_BEGIN

/// One way of looking: the glyph, what it means (prose, for the prompt note), the fixed
/// arguments it adds to the call, and an optional line put before the intent.
@interface APGlyphModulation : NSObject
+ (instancetype)modulationWithGlyph:(NSString *)glyph
                            meaning:(NSString *)meaning
                          arguments:(nullable NSDictionary<NSString *, id> *)arguments
                            framing:(nullable NSString *)framing;
@property (readonly, copy) NSString *glyph;      // as given (display form, e.g. "🏛️")
@property (readonly, copy) NSString *meaning;
@property (readonly, copy) NSDictionary<NSString *, id> *arguments;
@property (nullable, readonly, copy) NSString *framing;
- (instancetype)init NS_UNAVAILABLE;
@end

@interface APGlyphCallSyntax : NSObject

/// `trigger` is the glyph that opens a call (e.g. "👁️"); `textArgument` names the tool
/// argument that receives the bracketed intent. Glyphs are compared with emoji
/// variation selectors (U+FE0F / U+FE0E) removed, so "👁" and "👁️" are the same glyph.
+ (instancetype)syntaxWithTrigger:(NSString *)trigger
                             tool:(id<APTool>)tool
                     textArgument:(NSString *)textArgument
                      modulations:(NSArray<APGlyphModulation *> *)modulations;

@property (readonly, copy) NSString *trigger;
@property (readonly) id<APTool> tool;
@property (readonly, copy) NSString *textArgument;
@property (readonly, copy) NSArray<APGlyphModulation *> *modulations;

/// The modulation for a glyph as the model wrote it; nil when it is not one of ours.
- (nullable APGlyphModulation *)modulationForGlyph:(NSString *)glyph;

/// The tool arguments for one call: the modulation's fixed arguments plus the intent
/// (framing line first, when the modulation has one) under `textArgument`. nil for an
/// unknown glyph.
- (nullable NSDictionary<NSString *, id> *)argumentsForGlyph:(NSString *)glyph
                                                      intent:(NSString *)intent;

/// A paragraph for the system turn that teaches the syntax: the form, each modulation
/// and its meaning, and the tool's own description. Set `customPromptNote` to override
/// the default wording (for example, inward-facing Palimpsest memory syntax vs The Eye).
@property (readonly) NSString *promptNote;
@property (nullable, copy) NSString *customPromptNote;

/// A glyph with variation selectors removed — the comparison form.
+ (NSString *)normalizedGlyph:(NSString *)glyph;

- (instancetype)init NS_UNAVAILABLE;

@end

/// What the scanner hands back, in stream order: visible text, or one completed call.
@interface APGlyphScanEvent : NSObject
/// Text to show (nil for a call).
@property (nullable, readonly, copy) NSString *text;
/// A call: the modulation glyph as written, the bracketed intent (trimmed), and the
/// syntax that matched (for multi-syntax scanners).
@property (nullable, readonly, copy) NSString *glyph;
@property (nullable, readonly, copy) NSString *intent;
@property (nullable, readonly, strong) APGlyphCallSyntax *syntax;
@property (readonly) BOOL isCall;
@end

/// Incremental recognizer over the streamed ANSWER text. Feed it the text deltas in
/// order; it passes prose through and withholds a line only while that line can still
/// become a call:
///
///     line start, optional spaces · trigger · modulation · "[" intent "]"
///
/// (spaces between the three parts are optional). The line may be wrapped in Markdown
/// code-span or emphasis markers (`…`, **…**, *…*): up to three of them before the
/// trigger and the run directly after the closing bracket are part of the call and are
/// dropped with it. A trigger anywhere else on a line, a
/// trigger followed by an unknown glyph, or a line that stops matching is prose and is
/// released unchanged — a decorative Eye never calls. Brackets inside the intent nest;
/// the call completes at the bracket that closes the first one. An intent may wrap over
/// lines but not over a blank line, and not beyond `APGlyphCallMaximumIntentLength`
/// characters: past either the line is released as prose.
///
/// Deltas may split anywhere, including inside a surrogate pair or before a variation
/// selector. Not thread-safe; one scanner per turn.
@interface APGlyphCallScanner : NSObject

- (instancetype)initWithSyntax:(APGlyphCallSyntax *)syntax;
/// Multi-syntax scanner: recognizes any of `syntaxes` (e.g. The Eye 👁️ + The Key 🗝️).
/// Each call event carries its matched `syntax`.
- (instancetype)initWithSyntaxes:(NSArray<APGlyphCallSyntax *> *)syntaxes;

/// Consume the next piece of answer text; returns what can be released now.
- (NSArray<APGlyphScanEvent *> *)feed:(NSString *)text;

/// The answer text is interrupted or over (a thought channel opens, a tool response
/// is spliced, the turn ends): release anything withheld as prose, and start the next
/// text at a line start.
- (NSArray<APGlyphScanEvent *> *)flush;

- (instancetype)init NS_UNAVAILABLE;

@end

FOUNDATION_EXPORT const NSUInteger APGlyphCallMaximumIntentLength;

NS_ASSUME_NONNULL_END
