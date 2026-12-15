//  APGlyphCall — see header. Pure Foundation, model-free: the unit tests cover the
//  scanner and the argument mapping without a bundle.
#import "APGlyphCall.h"

const NSUInteger APGlyphCallMaximumIntentLength = 4000;

static BOOL apIsVariationSelector(unichar c) { return c == 0xFE0F || c == 0xFE0E; }
static BOOL apIsInlineSpace(unichar c)       { return c == ' ' || c == '\t' || c == 0x00A0; }
static BOOL apIsNewline(unichar c)           { return c == '\n' || c == '\r'; }
/// Markdown emphasis or code-span markers a model may put around a call line.
static BOOL apIsWrapper(unichar c)           { return c == '`' || c == '*' || c == '_'; }
static const NSUInteger kMaximumWrapperLength = 3;

#pragma mark - APGlyphModulation

@implementation APGlyphModulation

+ (instancetype)modulationWithGlyph:(NSString *)glyph meaning:(NSString *)meaning
                          arguments:(NSDictionary<NSString *, id> *)arguments
                            framing:(NSString *)framing {
    APGlyphModulation * m = [[self alloc] initPrivate];
    m->_glyph = [glyph copy];
    m->_meaning = [meaning copy];
    m->_arguments = [arguments copy] ?: @{};
    m->_framing = framing.length ? [framing copy] : nil;
    return m;
}

- (instancetype)initPrivate { return [super init]; }

@end

#pragma mark - APGlyphCallSyntax

@implementation APGlyphCallSyntax {
    NSString * _normalizedTrigger;
    NSDictionary<NSString *, APGlyphModulation *> * _byGlyph;   // normalized glyph → modulation
}

+ (NSString *)normalizedGlyph:(NSString *)glyph {
    NSMutableString * out = [NSMutableString stringWithCapacity:glyph.length];
    for (NSUInteger i = 0; i < glyph.length; i++) {
        unichar c = [glyph characterAtIndex:i];
        if (!apIsVariationSelector(c)) [out appendFormat:@"%C", c];
    }
    return [out stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

+ (instancetype)syntaxWithTrigger:(NSString *)trigger tool:(id<APTool>)tool
                     textArgument:(NSString *)textArgument
                      modulations:(NSArray<APGlyphModulation *> *)modulations {
    APGlyphCallSyntax * s = [[self alloc] initPrivate];
    s->_trigger = [trigger copy];
    s->_normalizedTrigger = [self normalizedGlyph:trigger];
    s->_tool = tool;
    s->_textArgument = [textArgument copy];
    s->_modulations = [modulations copy];
    NSMutableDictionary * byGlyph = [NSMutableDictionary dictionary];
    for (APGlyphModulation * m in modulations) byGlyph[[self normalizedGlyph:m.glyph]] = m;
    s->_byGlyph = byGlyph;
    return s;
}

- (instancetype)initPrivate { return [super init]; }

- (NSString *)normalizedTrigger { return _normalizedTrigger; }

- (APGlyphModulation *)modulationForGlyph:(NSString *)glyph {
    return _byGlyph[[APGlyphCallSyntax normalizedGlyph:glyph]];
}

- (NSDictionary<NSString *, id> *)argumentsForGlyph:(NSString *)glyph intent:(NSString *)intent {
    APGlyphModulation * m = [self modulationForGlyph:glyph];
    if (!m) return nil;
    NSMutableDictionary * args = [m.arguments mutableCopy];
    args[_textArgument] = m.framing ? [NSString stringWithFormat:@"%@\n\n%@", m.framing, intent]
                                    : intent;
    return args;
}

- (NSString *)promptNote {
    if (_customPromptNote.length) return _customPromptNote;
    APGlyphModulation * first = _modulations.firstObject;
    NSMutableString * note = [NSMutableString string];
    [note appendFormat:
        @"## The %@ — looking outward\n\n"
        @"You can look beyond yourself by writing one line of exactly this form, on a line of its own:\n\n"
        @"%@ %@ [what you want to know, in your own words]\n\n"
        @"%@ opens the look, the second glyph says how to look, and the brackets hold your intent — "
        @"a complete, self-contained question or description. No other syntax is needed.\n\n"
        @"Ways of looking:\n",
        _trigger, _trigger, first.glyph ?: @"", _trigger];
    for (APGlyphModulation * m in _modulations)
        [note appendFormat:@"- %@ — %@\n", m.glyph, m.meaning];
    [note appendFormat:
        @"\nWhat the look does: %@\n\n"
        @"After the closing bracket, stop and wait: the answer is returned to you before you "
        @"continue, and it can take a few minutes. %@ anywhere else in your writing is only a "
        @"glyph and looks at nothing.",
        _tool.toolDescription, _trigger];
    return note;
}

@end

#pragma mark - APGlyphScanEvent

@implementation APGlyphScanEvent

+ (instancetype)eventWithText:(NSString *)text {
    APGlyphScanEvent * e = [[self alloc] init];
    e->_text = [text copy];
    return e;
}

+ (instancetype)eventWithGlyph:(NSString *)glyph intent:(NSString *)intent syntax:(nullable APGlyphCallSyntax *)syntax {
    APGlyphScanEvent * e = [[self alloc] init];
    e->_glyph = [glyph copy];
    e->_intent = [intent copy];
    e->_syntax = syntax;
    return e;
}

- (BOOL)isCall { return _glyph != nil; }

@end

#pragma mark - APGlyphCallScanner

typedef NS_ENUM(NSInteger, APGlyphMatch) {
    APGlyphMatchFail     = 0,   // this line is prose
    APGlyphMatchPartial  = 1,   // could still become a call — wait for more text
    APGlyphMatchComplete = 2,
};

@implementation APGlyphCallScanner {
    NSArray<APGlyphCallSyntax *> * _syntaxes;
    NSArray<NSString *> * _triggers;    // normalized, parallel to _syntaxes
    NSMutableString * _buffer;          // text not yet released
    BOOL _atLineStart;                  // the buffer begins at a line start
    BOOL _afterCall;                    // drop the whitespace that follows a call
    BOOL _afterCallWrapper;             // …and, directly after its "]", the closing wrapper
}

- (instancetype)initWithSyntax:(APGlyphCallSyntax *)syntax {
    return [self initWithSyntaxes:syntax ? @[ syntax ] : @[]];
}

- (instancetype)initWithSyntaxes:(NSArray<APGlyphCallSyntax *> *)syntaxes {
    if ((self = [super init])) {
        _syntaxes = [syntaxes copy] ?: @[];
        NSMutableArray<NSString *> * trigs = [NSMutableArray arrayWithCapacity:_syntaxes.count];
        for (APGlyphCallSyntax * s in _syntaxes) [trigs addObject:[s normalizedTrigger]];
        _triggers = trigs;
        _buffer = [NSMutableString string];
        _atLineStart = YES;
    }
    return self;
}

/// Match one syntax at the head of the buffer (which begins at a line start).
- (APGlyphMatch)matchSyntax:(APGlyphCallSyntax *)syntax
                    trigger:(NSString *)trigger
                     length:(NSUInteger *)outLength
                      glyph:(NSString **)outGlyph
                     intent:(NSString **)outIntent {
    NSString * b = _buffer;
    const NSUInteger n = b.length;
    NSUInteger i = 0;
    while (i < n && apIsInlineSpace([b characterAtIndex:i])) i++;
    if (i == n) return APGlyphMatchPartial;

    // ---- optional Markdown wrapper: `call`, **call**, *call* ----
    NSUInteger wrapper = 0;
    while (i < n && wrapper < kMaximumWrapperLength && apIsWrapper([b characterAtIndex:i])) { i++; wrapper++; }
    if (wrapper) {
        while (i < n && apIsInlineSpace([b characterAtIndex:i])) i++;
        if (i == n) return APGlyphMatchPartial;
    }

    // ---- trigger (variation selectors ignored) ----
    for (NSUInteger k = 0; k < trigger.length; k++, i++) {
        if (i == n) return APGlyphMatchPartial;
        if ([b characterAtIndex:i] != [trigger characterAtIndex:k]) return APGlyphMatchFail;
    }
    while (i < n && (apIsVariationSelector([b characterAtIndex:i]) ||
                     apIsInlineSpace([b characterAtIndex:i]))) i++;
    if (i == n) return APGlyphMatchPartial;

    // ---- modulation: one composed character that is one of ours ----
    unichar c = [b characterAtIndex:i];
    if (c == '[' || apIsNewline(c) || c < 0x80) return APGlyphMatchFail;
    if (CFStringIsSurrogateHighCharacter(c) && i + 1 == n) return APGlyphMatchPartial;
    NSRange cluster = [b rangeOfComposedCharacterSequenceAtIndex:i];
    if (NSMaxRange(cluster) == n) return APGlyphMatchPartial;   // a selector may still follow
    NSString * glyph = [b substringWithRange:cluster];
    if (![syntax modulationForGlyph:glyph]) return APGlyphMatchFail;
    i = NSMaxRange(cluster);

    // ---- "[" ----
    while (i < n && apIsInlineSpace([b characterAtIndex:i])) i++;
    if (i == n) return APGlyphMatchPartial;
    if ([b characterAtIndex:i] != '[') return APGlyphMatchFail;
    const NSUInteger intentStart = ++i;

    // ---- intent: nested brackets, no blank line, bounded ----
    NSInteger depth = 1;
    BOOL lineIsBlank = NO;      // only whitespace since the last newline
    for (; i < n; i++) {
        c = [b characterAtIndex:i];
        if (c == '\n') {
            if (lineIsBlank) return APGlyphMatchFail;
            lineIsBlank = YES;
            continue;
        }
        if (!apIsInlineSpace(c) && c != '\r') lineIsBlank = NO;
        if (c == '[') depth++;
        else if (c == ']' && --depth == 0) {
            NSString * intent = [[b substringWithRange:NSMakeRange(intentStart, i - intentStart)]
                stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
            if (intent.length == 0) return APGlyphMatchFail;
            *outLength = i + 1;
            *outGlyph = glyph;
            *outIntent = intent;
            return APGlyphMatchComplete;
        }
        if (i - intentStart >= APGlyphCallMaximumIntentLength) return APGlyphMatchFail;
    }
    return APGlyphMatchPartial;
}

- (APGlyphMatch)matchLength:(NSUInteger *)outLength glyph:(NSString **)outGlyph
                     intent:(NSString **)outIntent syntax:(APGlyphCallSyntax **)outSyntax {
    BOOL anyPartial = NO;
    for (NSUInteger idx = 0; idx < _syntaxes.count; idx++) {
        APGlyphCallSyntax * s = _syntaxes[idx];
        APGlyphMatch m = [self matchSyntax:s trigger:_triggers[idx]
                                    length:outLength glyph:outGlyph intent:outIntent];
        if (m == APGlyphMatchComplete) {
            if (outSyntax) *outSyntax = s;
            return APGlyphMatchComplete;
        }
        if (m == APGlyphMatchPartial) anyPartial = YES;
    }
    return anyPartial ? APGlyphMatchPartial : APGlyphMatchFail;
}

static void apAppendText(NSMutableArray<APGlyphScanEvent *> * events, NSString * text) {
    if (text.length == 0) return;
    APGlyphScanEvent * last = events.lastObject;
    if (last && !last.isCall) {
        [events removeLastObject];
        text = [last.text stringByAppendingString:text];
    }
    [events addObject:[APGlyphScanEvent eventWithText:text]];
}

- (NSArray<APGlyphScanEvent *> *)feed:(NSString *)text {
    NSMutableArray<APGlyphScanEvent *> * events = [NSMutableArray array];
    [_buffer appendString:text ?: @""];

    while (_buffer.length) {
        if (_afterCall) {
            // The rest of the call's line is whitespace as far as the reader goes.
            NSUInteger i = 0;
            BOOL sawNewline = NO;
            while (i < _buffer.length) {
                unichar c = [_buffer characterAtIndex:i];
                if (_afterCallWrapper && apIsWrapper(c)) { i++; continue; }
                _afterCallWrapper = NO;         // a wrapper closes only right after "]"
                if (apIsNewline(c)) sawNewline = YES;
                else if (!apIsInlineSpace(c)) break;
                i++;
            }
            if (sawNewline) _atLineStart = YES;
            const BOOL more = i < _buffer.length;
            [_buffer deleteCharactersInRange:NSMakeRange(0, i)];
            if (!more) break;               // still only whitespace — keep dropping
            _afterCall = NO;
            continue;
        }

        if (_atLineStart) {
            NSUInteger length = 0;
            NSString * glyph = nil, * intent = nil;
            APGlyphCallSyntax * matchedSyntax = nil;
            APGlyphMatch match = [self matchLength:&length glyph:&glyph intent:&intent syntax:&matchedSyntax];
            if (match == APGlyphMatchPartial) break;            // withhold
            if (match == APGlyphMatchComplete) {
                [events addObject:[APGlyphScanEvent eventWithGlyph:glyph intent:intent syntax:matchedSyntax]];
                [_buffer deleteCharactersInRange:NSMakeRange(0, length)];
                _atLineStart = NO;
                _afterCall = YES;
                _afterCallWrapper = YES;
                continue;
            }
            _atLineStart = NO;                                  // prose: release the line
        }

        // Release through the next newline (the following text is a line start), or all.
        NSRange newline = [_buffer rangeOfString:@"\n"];
        NSUInteger end = newline.location == NSNotFound ? _buffer.length : NSMaxRange(newline);
        if (newline.location == NSNotFound &&
            CFStringIsSurrogateHighCharacter([_buffer characterAtIndex:end - 1])) {
            end -= 1;                                           // never split a pair
            if (end == 0) break;
        }
        apAppendText(events, [_buffer substringToIndex:end]);
        [_buffer deleteCharactersInRange:NSMakeRange(0, end)];
        if (newline.location != NSNotFound) _atLineStart = YES;
    }
    return events;
}

- (NSArray<APGlyphScanEvent *> *)flush {
    NSMutableArray<APGlyphScanEvent *> * events = [NSMutableArray array];
    if (!_afterCall) apAppendText(events, _buffer);
    [_buffer setString:@""];
    _atLineStart = YES;
    _afterCall = NO;
    _afterCallWrapper = NO;
    return events;
}

@end
