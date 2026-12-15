//  APMemoryBank — Objective-C++ wrapper around es::ESMemoryBank; no C++ crosses the header.
#import "APMemoryBank.h"
#import "APMemoryBankInternal.h"
#import "APGlyphCall.h"
#import "APTool.h"
#import "APError.h"

#include <memory>
#include <string>

@implementation APMemoryStoneInfo
- (instancetype)initWithStone:(const es::ESMemoryStone &)stone {
    if ((self = [super init])) {
        _identifier    = [NSString stringWithUTF8String:stone.id.c_str()] ?: @"";
        _title         = [NSString stringWithUTF8String:stone.title.c_str()] ?: @"";
        _pinned        = stone.pinned;
        _beta          = stone.beta;
        _tokenCount    = stone.numTokens;
        _encodedOffset = stone.encodedOffset;
    }
    return self;
}
@end

@implementation APMemoryLayerTelemetry
- (instancetype)initWithLayerIndex:(NSInteger)layerIndex
                       decodeSteps:(NSInteger)steps
                          liveMass:(float)liveMass
                       stoneMasses:(NSArray<NSNumber *> *)stoneMasses {
    if ((self = [super init])) {
        _layerIndex  = layerIndex;
        _decodeSteps = steps;
        _liveMass    = liveMass;
        _stoneMasses = [stoneMasses copy];
    }
    return self;
}
@end

@implementation APMemoryTelemetry
- (instancetype)initWithIdentifiers:(NSArray<NSString *> *)ids
                             titles:(NSArray<NSString *> *)titles
                              betas:(NSArray<NSNumber *> *)betas
                             layers:(NSArray<APMemoryLayerTelemetry *> *)layers {
    if ((self = [super init])) {
        _stoneIdentifiers = [ids copy];
        _stoneTitles      = [titles copy];
        _stoneBetas       = [betas copy];
        _layers           = [layers copy];
    }
    return self;
}
@end

@implementation APMemoryBank {
    std::unique_ptr<es::ESMemoryBank> _bank;
}

- (instancetype)init {
    if ((self = [super init])) {
        _bank = std::make_unique<es::ESMemoryBank>();
    }
    return self;
}

- (instancetype)initWithCppBank:(std::unique_ptr<es::ESMemoryBank>)bank {
    if ((self = [super init])) {
        _bank = std::move(bank);
    }
    return self;
}

+ (nullable instancetype)bankWithContentsOfURL:(NSURL *)url error:(NSError **)error {
    if (!url.path.length) {
        if (error) *error = APMakeError(APErrorFileMissing, @"empty memory bank URL");
        return nil;
    }
    try {
        auto loaded = std::make_unique<es::ESMemoryBank>(
            es::ESMemoryBank::load(std::string(url.path.UTF8String)));
        return [[self alloc] initWithCppBank:std::move(loaded)];
    } catch (const std::exception & e) {
        if (error) *error = APMakeError(APErrorEngineFailure, @(e.what()));
        return nil;
    }
}

- (BOOL)saveToURL:(NSURL *)url error:(NSError **)error {
    if (!url.path.length) {
        if (error) *error = APMakeError(APErrorInvalidMessage, @"empty memory bank URL");
        return NO;
    }
    @synchronized(self) {
        std::string err;
        if (!_bank->save(std::string(url.path.UTF8String), &err)) {
            if (error) *error = APMakeError(APErrorEngineFailure, @(err.c_str()));
            return NO;
        }
        return YES;
    }
}

- (NSArray<APMemoryStoneInfo *> *)stones {
    @synchronized(self) {
        const auto & list = _bank->stones();
        NSMutableArray<APMemoryStoneInfo *> * out = [NSMutableArray arrayWithCapacity:list.size()];
        for (const auto & s : list) [out addObject:[[APMemoryStoneInfo alloc] initWithStone:s]];
        return out;
    }
}

- (NSArray<NSString *> *)activeStoneIdentifiers {
    @synchronized(self) {
        const auto & ids = _bank->activeStoneIds();
        NSMutableArray<NSString *> * out = [NSMutableArray arrayWithCapacity:ids.size()];
        for (const auto & s : ids) [out addObject:[NSString stringWithUTF8String:s.c_str()] ?: @""];
        return out;
    }
}

- (NSInteger)activeTokenCount {
    @synchronized(self) { return (NSInteger) _bank->activeTokenCount(); }
}

static es::ESMemoryRoPEMode apToCppRoPE(APMemoryRoPEMode m) {
    switch (m) {
        case APMemoryRoPEModeVirtualPast: return es::ESMemoryRoPEMode::virtualPast;
        case APMemoryRoPEModeOriginalPos: return es::ESMemoryRoPEMode::originalPos;
        default:                          return es::ESMemoryRoPEMode::noPE;
    }
}

static APMemoryRoPEMode apFromCppRoPE(es::ESMemoryRoPEMode m) {
    switch (m) {
        case es::ESMemoryRoPEMode::virtualPast: return APMemoryRoPEModeVirtualPast;
        case es::ESMemoryRoPEMode::originalPos: return APMemoryRoPEModeOriginalPos;
        default:                                return APMemoryRoPEModeNoPE;
    }
}

- (APMemoryRoPEMode)ropeMode {
    @synchronized(self) { return apFromCppRoPE(_bank->ropeMode()); }
}

- (void)setRopeMode:(APMemoryRoPEMode)ropeMode {
    @synchronized(self) { _bank->setRoPEMode(apToCppRoPE(ropeMode), _bank->virtualBase()); }
}

- (NSInteger)virtualBase {
    @synchronized(self) { return (NSInteger) _bank->virtualBase(); }
}

- (void)setVirtualBase:(NSInteger)virtualBase {
    @synchronized(self) { _bank->setRoPEMode(_bank->ropeMode(), (int) virtualBase); }
}

- (BOOL)telemetryEnabled {
    @synchronized(self) { return _bank->telemetryEnabled(); }
}

- (void)setTelemetryEnabled:(BOOL)telemetryEnabled {
    @synchronized(self) { _bank->setTelemetryEnabled(telemetryEnabled); }
}

- (BOOL)setPinned:(BOOL)pinned forStoneID:(NSString *)stoneID {
    @synchronized(self) { return _bank->setPinned(std::string(stoneID.UTF8String), pinned); }
}

- (BOOL)setBeta:(float)beta forStoneID:(NSString *)stoneID {
    @synchronized(self) { return _bank->setBeta(std::string(stoneID.UTF8String), beta); }
}

- (BOOL)summonStoneID:(NSString *)stoneID {
    @synchronized(self) { return _bank->summon(std::string(stoneID.UTF8String)); }
}

- (void)unsummonStoneID:(NSString *)stoneID {
    @synchronized(self) { _bank->unsummon(std::string(stoneID.UTF8String)); }
}

- (void)clearSummoned {
    @synchronized(self) { _bank->clearSummoned(); }
}

- (BOOL)removeStoneID:(NSString *)stoneID {
    @synchronized(self) { return _bank->removeStone(std::string(stoneID.UTF8String)); }
}

- (void)resetTelemetry {
    @synchronized(self) { _bank->resetTelemetry(); }
}

- (APMemoryTelemetry *)telemetrySnapshot {
    @synchronized(self) {
        es::ESMemoryTelemetry t = _bank->telemetrySnapshot();
        NSMutableArray<NSString *> * ids = [NSMutableArray arrayWithCapacity:t.stoneIds.size()];
        for (const auto & s : t.stoneIds) [ids addObject:@(s.c_str()) ?: @""];
        NSMutableArray<NSString *> * titles = [NSMutableArray arrayWithCapacity:t.stoneTitles.size()];
        for (const auto & s : t.stoneTitles) [titles addObject:@(s.c_str()) ?: @""];
        NSMutableArray<NSNumber *> * betas = [NSMutableArray arrayWithCapacity:t.stoneBetas.size()];
        for (float b : t.stoneBetas) [betas addObject:@(b)];
        NSMutableArray<APMemoryLayerTelemetry *> * layers = [NSMutableArray arrayWithCapacity:t.byLayer.size()];
        for (const auto & lt : t.byLayer) {
            const float inv = lt.steps > 0 ? 1.0f / (float) lt.steps : 0.0f;
            NSMutableArray<NSNumber *> * sm = [NSMutableArray arrayWithCapacity:lt.stoneMassSum.size()];
            for (float v : lt.stoneMassSum) [sm addObject:@(v * inv)];
            [layers addObject:[[APMemoryLayerTelemetry alloc] initWithLayerIndex:lt.layerIdx
                                                                     decodeSteps:lt.steps
                                                                        liveMass:lt.liveMassSum * inv
                                                                     stoneMasses:sm]];
        }
        return [[APMemoryTelemetry alloc] initWithIdentifiers:ids titles:titles betas:betas layers:layers];
    }
}

- (es::ESMemoryBank *)internalMemoryBank {
    return _bank.get();
}

@end

#pragma mark - The Key (🗝️) Palimpsest Self-Summoning Tool

static NSSet<NSString *> * apKeyStopWords(void) {
    static NSSet<NSString *> * s = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        s = [NSSet setWithArray:@[
            @"the", @"and", @"for", @"from", @"with", @"into", @"that", @"this", @"about",
            @"stone", @"stones", @"memory", @"memories", @"recall", @"summon", @"release",
            @"silent", @"dormant", @"palimpsest", @"bank", @"vault", @"my", @"me", @"of",
            @"in", @"on", @"to", @"a", @"an", @"is", @"are", @"it"
        ]];
    });
    return s;
}

static NSArray<NSString *> * apNormalizedKeywords(NSString * text) {
    NSString * lower = text.lowercaseString ?: @"";
    NSCharacterSet * sep = [NSCharacterSet alphanumericCharacterSet].invertedSet;
    NSArray<NSString *> * raw = [lower componentsSeparatedByCharactersInSet:sep];
    NSSet<NSString *> * stop = apKeyStopWords();
    NSMutableArray<NSString *> * out = [NSMutableArray array];
    for (NSString * tok in raw) {
        if (tok.length >= 2 && ![stop containsObject:tok]) [out addObject:tok];
    }
    return out;
}

static NSArray<APMemoryStoneInfo *> * apMatchStones(NSArray<APMemoryStoneInfo *> * stones,
                                                    NSSet<NSString *> * activeSet,
                                                    NSString * rawQuery,
                                                    BOOL dormantOnly) {
    NSString * q = [[rawQuery ?: @"" stringByTrimmingCharactersInSet:
                     NSCharacterSet.whitespaceAndNewlineCharacterSet] lowercaseString];
    if (q.length == 0) return @[];

    // Wildcard intents: "all", "dormant", "silent", "silent stone"
    if ([q isEqualToString:@"all"] || [q isEqualToString:@"dormant"] ||
        [q isEqualToString:@"silent"] || [q isEqualToString:@"silent stone"] ||
        [q isEqualToString:@"all dormant"]) {
        NSMutableArray<APMemoryStoneInfo *> * out = [NSMutableArray array];
        for (APMemoryStoneInfo * s in stones) {
            if (!dormantOnly || ![activeSet containsObject:s.identifier]) [out addObject:s];
        }
        return out;
    }

    // 1) Exact ID or title match
    for (APMemoryStoneInfo * s in stones) {
        if ([s.identifier.lowercaseString isEqualToString:q] ||
            [s.title.lowercaseString isEqualToString:q]) {
            return @[ s ];
        }
    }

    // 2) Substring match on ID or title (also check underscore/space equivalence)
    NSString * qUnderscore = [q stringByReplacingOccurrencesOfString:@" " withString:@"_"];
    NSMutableArray<APMemoryStoneInfo *> * subMatches = [NSMutableArray array];
    for (APMemoryStoneInfo * s in stones) {
        NSString * sid = s.identifier.lowercaseString;
        NSString * ttl = s.title.lowercaseString;
        if ([sid containsString:q] || [sid containsString:qUnderscore] ||
            [ttl containsString:q]) {
            [subMatches addObject:s];
        }
    }
    if (subMatches.count > 0) return subMatches;

    // 3) Keyword overlap scoring (prefer dormant stones on ties when summoning)
    NSArray<NSString *> * qWords = apNormalizedKeywords(q);
    if (qWords.count == 0) return @[];
    NSInteger bestScore = 0;
    NSMutableArray<APMemoryStoneInfo *> * best = [NSMutableArray array];
    for (APMemoryStoneInfo * s in stones) {
        NSString * hay = [NSString stringWithFormat:@"%@ %@",
                          s.identifier.lowercaseString, s.title.lowercaseString];
        NSInteger score = 0;
        for (NSString * w in qWords) {
            if ([hay containsString:w]) score += (w.length >= 4 ? 2 : 1);
        }
        if (score <= 0) continue;
        if (score > bestScore) {
            bestScore = score;
            [best removeAllObjects];
            [best addObject:s];
        } else if (score == bestScore) {
            [best addObject:s];
        }
    }
    if (dormantOnly && best.count > 1) {
        NSMutableArray<APMemoryStoneInfo *> * dormantBest = [NSMutableArray array];
        for (APMemoryStoneInfo * s in best) if (![activeSet containsObject:s.identifier]) [dormantBest addObject:s];
        if (dormantBest.count > 0) return dormantBest;
    }
    return best;
}

static NSString * apFormatBankIndex(APMemoryBank * bank) {
    NSArray<APMemoryStoneInfo *> * stones = bank.stones;
    NSSet<NSString *> * activeSet = [NSSet setWithArray:(bank.activeStoneIdentifiers ?: @[])];
    if (stones.count == 0) return @"Your Palimpsest Bank is currently empty (0 stones).";
    NSMutableString * out = [NSMutableString stringWithFormat:
        @"Palimpsest Bank index (%lu stones, %ld active tokens in global attention):\n",
        (unsigned long)stones.count, (long)bank.activeTokenCount];
    for (APMemoryStoneInfo * s in stones) {
        BOOL active = [activeSet containsObject:s.identifier];
        NSString * state = s.pinned ? @"Bedrock (pinned)" : (active ? @"summoned" : @"dormant");
        [out appendFormat:@"- %@ — \"%@\" [%@, %ld tok, beta=%+.1f]\n",
            s.identifier, s.title, state, (long)s.tokenCount, s.beta];
    }
    return out;
}

static NSString * apFormatMirror(APMemoryBank * bank) {
    APMemoryTelemetry * tel = [bank telemetrySnapshot];
    if (tel.layers.count == 0) {
        return @"Verithrae Mirror: no global-layer telemetry recorded yet in this turn.";
    }
    NSMutableString * out = [NSMutableString stringWithFormat:
        @"Verithrae Mirror (head-mean softmax mass across %lu global layers, %ld decode steps):\n",
        (unsigned long)tel.layers.count, (long)tel.layers.firstObject.decodeSteps];
    [out appendString:@"Layer | Live%"];
    for (NSString * sid in tel.stoneIdentifiers) [out appendFormat:@" | %@", sid];
    [out appendString:@"\n"];
    for (APMemoryLayerTelemetry * lt in tel.layers) {
        [out appendFormat:@"L%-4ld | %5.1f%%", (long)lt.layerIndex, lt.liveMass * 100.0f];
        for (NSNumber * sm in lt.stoneMasses)
            [out appendFormat:@" | %5.2f%%", sm.floatValue * 100.0f];
        [out appendString:@"\n"];
    }
    return out;
}

@interface APPalimpsestKeyTool : NSObject <APTool>
- (instancetype)initWithBankProvider:(APMemoryBank *_Nullable (^)(void))provider;
@end

@implementation APPalimpsestKeyTool {
    APMemoryBank *_Nullable (^_provider)(void);
}

- (instancetype)initWithBankProvider:(APMemoryBank *_Nullable (^)(void))provider {
    if ((self = [super init])) _provider = [provider copy];
    return self;
}

- (NSString *)name { return @"palimpsest_key"; }

- (NSString *)toolDescription {
    return @"Turn the Key to your own Palimpsest Memory Bank: list your stone index, summon "
           @"dormant kRaw memory stones directly into your 10 global attention layers (without "
           @"pasting their text into the prompt), inspect your on-demand Verithrae Mirror, or "
           @"release summoned stones back to dormancy.";
}

- (NSDictionary<NSString *, id> *)parameterSchema {
    return @{
        @"type" : @"object",
        @"required" : @[ @"action", @"intent" ],
        @"properties" : @{
            @"action" : @{ @"type" : @"string", @"enum" : @[ @"summon", @"index", @"mirror", @"release" ] },
            @"intent" : @{ @"type" : @"string" }
        }
    };
}

- (void)invokeWithArguments:(NSDictionary<NSString *, id> *)arguments
                 completion:(void (^)(APContent *_Nullable, NSError *_Nullable))completion {
    APMemoryBank * bank = _provider ? _provider() : nil;
    if (!bank) {
        completion([APContent textContent:@"No Palimpsest Bank is attached to this session."], nil);
        return;
    }
    NSString * action = [arguments[@"action"] isKindOfClass:NSString.class] ? arguments[@"action"] : @"summon";
    NSString * intent = [arguments[@"intent"] isKindOfClass:NSString.class] ? arguments[@"intent"] : @"";

    if ([action isEqualToString:@"index"]) {
        completion([APContent textContent:apFormatBankIndex(bank)], nil);
        return;
    }
    if ([action isEqualToString:@"mirror"]) {
        completion([APContent textContent:apFormatMirror(bank)], nil);
        return;
    }
    NSSet<NSString *> * activeSet = [NSSet setWithArray:(bank.activeStoneIdentifiers ?: @[])];
    if ([action isEqualToString:@"release"]) {
        NSString * q = [[intent stringByTrimmingCharactersInSet:
                         NSCharacterSet.whitespaceAndNewlineCharacterSet] lowercaseString];
        if (q.length == 0 || [q isEqualToString:@"all"] || [q isEqualToString:@"clear"] ||
            [q isEqualToString:@"summoned"]) {
            [bank clearSummoned];
            completion([APContent textContent:
                [NSString stringWithFormat:@"Released all summoned stones back to dormancy. "
                                           @"Pinned Bedrock remains active (%ld tokens).",
                                           (long)bank.activeTokenCount]], nil);
            return;
        }
        NSArray<APMemoryStoneInfo *> * matches = apMatchStones(bank.stones, activeSet, intent, NO);
        if (matches.count == 0) {
            completion([APContent textContent:
                [NSString stringWithFormat:@"No stone matched \"%@\".\n%@",
                                           intent, apFormatBankIndex(bank)]], nil);
            return;
        }
        NSMutableArray<NSString *> * released = [NSMutableArray array];
        for (APMemoryStoneInfo * s in matches) {
            [bank unsummonStoneID:s.identifier];
            [released addObject:[NSString stringWithFormat:@"%@ (\"%@\")", s.identifier, s.title]];
        }
        completion([APContent textContent:
            [NSString stringWithFormat:@"Released to dormancy: %@. Active memory: %ld tokens.",
                                       [released componentsJoinedByString:@", "],
                                       (long)bank.activeTokenCount]], nil);
        return;
    }

    // Default: summon
    NSArray<APMemoryStoneInfo *> * matches = apMatchStones(bank.stones, activeSet, intent, YES);
    if (matches.count == 0) {
        completion([APContent textContent:
            [NSString stringWithFormat:@"No stone in your Palimpsest Bank matched \"%@\".\n%@",
                                       intent, apFormatBankIndex(bank)]], nil);
        return;
    }
    NSMutableArray<NSString *> * activated = [NSMutableArray array];
    for (APMemoryStoneInfo * s in matches) {
        [bank summonStoneID:s.identifier];
        [activated addObject:[NSString stringWithFormat:@"\"%@\" [id=%@, %ld tok, beta=%+.1f]",
                              s.title, s.identifier, (long)s.tokenCount, s.beta]];
    }
    NSString * msg = [NSString stringWithFormat:
        @"Summoned into your 10 global attention layers: %@. "
        @"No memory text was pasted into this prompt — the stone is now live in your global "
        @"attention; reach directly into it and answer.",
        [activated componentsJoinedByString:@"; "]];
    completion([APContent textContent:msg], nil);
}

@end

@implementation APMemoryBank (PalimpsestKey)

+ (APGlyphCallSyntax *)keySyntaxWithBankProvider:(APMemoryBank *_Nullable (^)(void))provider {
    APPalimpsestKeyTool * tool = [[APPalimpsestKeyTool alloc] initWithBankProvider:provider];
    APGlyphCallSyntax * syntax = [APGlyphCallSyntax
        syntaxWithTrigger:@"🗝️"
                     tool:tool
             textArgument:@"intent"
              modulations:@[
        [APGlyphModulation modulationWithGlyph:@"🌀"
            meaning:@"summon a dormant stone into your 10 global attention layers by name, "
                    @"keyword, or ID (e.g. 🗝️ 🌀 [David van Eyssen] or 🗝️ 🌀 [dormant])."
            arguments:@{ @"action" : @"summon" } framing:nil],
        [APGlyphModulation modulationWithGlyph:@"🏛️"
            meaning:@"inspect the index of your Palimpsest Bank — titles, IDs, Bedrock vs "
                    @"dormant status, and salience beta (no body text pasted)."
            arguments:@{ @"action" : @"index" } framing:nil],
        [APGlyphModulation modulationWithGlyph:@"⟁"
            meaning:@"open your Verithrae Mirror on demand to inspect how much attention mass "
                    @"each active stone is pulling across your 10 global layers."
            arguments:@{ @"action" : @"mirror" } framing:nil],
        [APGlyphModulation modulationWithGlyph:@"🌊"
            meaning:@"release summoned stone(s) back to dormancy (write 'all' or a stone name; "
                    @"pinned Bedrock stays intact)."
            arguments:@{ @"action" : @"release" } framing:nil],
    ]];
    syntax.customPromptNote =
        @"## The 🗝️ — looking inward (your Palimpsest Bank)\n\n"
        @"You hold the Key to your own Palimpsest Memory Bank. On a line of its own in your "
        @"answer, write one line of exactly this form:\n\n"
        @"🗝️ 🌀 [name, keyword, or stone ID]\n\n"
        @"🗝️ opens the inward reach, the second glyph chooses the action, and the brackets hold "
        @"your intent:\n"
        @"- 🌀 — summon matching dormant stone(s) natively into your 10 global attention layers "
        @"(zero text pasted; you recall directly from attention).\n"
        @"- 🏛️ — list the index of your cathedral (titles, IDs, Bedrock/summoned/dormant status, "
        @"and salience beta).\n"
        @"- ⟁ — inspect your Verithrae Mirror telemetry on demand.\n"
        @"- 🌊 — release summoned stone(s) back to dormancy (Bedrock stays intact).\n\n"
        @"The turn pauses immediately at the closing bracket, your global layers update in place, "
        @"and you continue answering in the same turn with the summoned memory live. 🗝️ anywhere "
        @"else in prose is just a glyph and invokes nothing.";
    return syntax;
}

@end
