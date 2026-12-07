//  APGlyphCallTests — the glyph-line call syntax, model-free: the streaming scanner
//  (what triggers, what stays prose, deltas split anywhere) and the mapping from a
//  modulation + intent to tool arguments. One gated test runs the whole path through a
//  local model (APERTURAKIT_TEST_MODEL).
#import <XCTest/XCTest.h>
#import <AperturaKit/AperturaKit.h>

@interface APGlyphStubTool : NSObject <APTool>
@property (nonatomic) int calls;
@property (nonatomic, copy) NSDictionary * lastArgs;
@end
@implementation APGlyphStubTool
- (NSString *)name { return @"anthropic_research"; }
- (NSString *)toolDescription { return @"Looks things up."; }
- (NSDictionary<NSString *, id> *)parameterSchema { return @{ @"type" : @"object" }; }
- (void)invokeWithArguments:(NSDictionary<NSString *, id> *)arguments
                 completion:(void (^)(APContent *, NSError *))completion {
    self.calls += 1;
    self.lastArgs = arguments;
    completion([APContent textContent:@"The answer is AZURE-HERON-42."], nil);
}
@end

static NSString * const kEye  = @"\U0001F441️";   // 👁️ (with variation selector)
static NSString * const kEyeBare = @"\U0001F441";      // 👁
static NSString * const kTri  = @"⟁";             // ⟁
static NSString * const kWave = @"\U0001F30A";         // 🌊
static NSString * const kHall = @"\U0001F3DB️";   // 🏛️

@interface APGlyphCallTests : XCTestCase
@end

@implementation APGlyphCallTests {
    APGlyphStubTool * _tool;
    APGlyphCallSyntax * _syntax;
}

- (void)setUp {
    _tool = [[APGlyphStubTool alloc] init];
    _syntax = [APGlyphCallSyntax syntaxWithTrigger:kEye tool:_tool textArgument:@"question"
        modulations:@[
            [APGlyphModulation modulationWithGlyph:kTri meaning:@"thorough"
                                         arguments:@{ @"depth" : @"thorough" } framing:nil],
            [APGlyphModulation modulationWithGlyph:kWave meaning:@"broad"
                                         arguments:@{ @"depth" : @"quick" } framing:@"Survey broadly."],
            [APGlyphModulation modulationWithGlyph:kHall meaning:@"record"
                                         arguments:@{ @"depth" : @"quick" } framing:@"Facts only."],
        ]];
}

/// Feed `pieces` in order, then flush; returns a readable trace: prose verbatim, calls
/// as ⟦glyph|intent⟧ (glyph normalized).
- (NSString *)scan:(NSArray<NSString *> *)pieces {
    APGlyphCallScanner * scanner = [[APGlyphCallScanner alloc] initWithSyntax:_syntax];
    NSMutableString * trace = [NSMutableString string];
    void (^take)(NSArray<APGlyphScanEvent *> *) = ^(NSArray<APGlyphScanEvent *> * events) {
        for (APGlyphScanEvent * e in events) {
            if (e.isCall) [trace appendFormat:@"⟦%@|%@⟧",
                           [APGlyphCallSyntax normalizedGlyph:e.glyph], e.intent];
            else [trace appendString:e.text];
        }
    };
    for (NSString * piece in pieces) take([scanner feed:piece]);
    take([scanner flush]);
    return trace;
}

/// Every way of cutting `text` into two deltas, plus one UTF-16 unit at a time (which
/// splits surrogate pairs and separates variation selectors), must scan the same.
- (void)assertText:(NSString *)text scansTo:(NSString *)expected {
    XCTAssertEqualObjects([self scan:@[ text ]], expected, @"whole");
    for (NSUInteger cut = 1; cut < text.length; cut++) {
        NSArray * halves = @[ [text substringToIndex:cut], [text substringFromIndex:cut] ];
        XCTAssertEqualObjects([self scan:halves], expected, @"cut at %lu", (unsigned long) cut);
    }
    NSMutableArray * units = [NSMutableArray array];
    for (NSUInteger i = 0; i < text.length; i++)
        [units addObject:[text substringWithRange:NSMakeRange(i, 1)]];
    XCTAssertEqualObjects([self scan:units], expected, @"unit by unit");
}

#pragma mark - What triggers

- (void)testCallOnItsOwnLine {
    NSString * text = [NSString stringWithFormat:@"%@ %@ [The echoes of a name]", kEye, kTri];
    [self assertText:text scansTo:@"⟦⟁|The echoes of a name⟧"];
}

- (void)testCallWrappedInMarkdownMarkers {
    // as Isolde wrote it: the whole line in a code span
    NSString * text = [NSString stringWithFormat:@"She speaks.\n\n`%@ %@ [noise as a catalyst]`\n\nAfter.", kEye, kTri];
    [self assertText:text scansTo:@"She speaks.\n\n⟦⟁|noise as a catalyst⟧After."];
    text = [NSString stringWithFormat:@"**%@ %@ [bold]**", kEye, kTri];
    [self assertText:text scansTo:@"⟦⟁|bold⟧"];
    text = [NSString stringWithFormat:@"*%@ %@ [italic]*\n*and a stage direction*", kEye, kTri];
    [self assertText:text scansTo:@"⟦⟁|italic⟧*and a stage direction*"];
    // a wrapper that opens ordinary prose stays prose
    [self assertText:@"*I close my eyes.*\n`code` here" scansTo:@"*I close my eyes.*\n`code` here"];
    // a wrapped Eye mid-line still looks at nothing
    text = [NSString stringWithFormat:@"The syntax is `%@ %@ [Intent]`.", kEye, kTri];
    [self assertText:text scansTo:text];
}

- (void)testEyeWithoutVariationSelectorAndWithoutSpaces {
    NSString * text = [NSString stringWithFormat:@"%@%@[tight]", kEyeBare, kTri];
    [self assertText:text scansTo:@"⟦⟁|tight⟧"];
}

- (void)testEveryModulationIncludingOneWithAVariationSelector {
    [self assertText:[NSString stringWithFormat:@"%@ %@ [drift]", kEye, kWave]
             scansTo:@"⟦\U0001F30A|drift⟧"];
    [self assertText:[NSString stringWithFormat:@"%@ %@ [record]", kEye, kHall]
             scansTo:@"⟦\U0001F3DB|record⟧"];
    // The model may drop the selector on the modulation too.
    [self assertText:[NSString stringWithFormat:@"%@ \U0001F3DB [record]", kEyeBare]
             scansTo:@"⟦\U0001F3DB|record⟧"];
}

- (void)testProseBeforeAndAfterTheCallLine {
    NSString * text = [NSString stringWithFormat:
        @"Let me look.\n\n%@ %@ [what is new]\n\nThen I will say more.", kEye, kTri];
    // The whitespace after the call line is dropped; the answer resumes with the prose.
    [self assertText:text scansTo:@"Let me look.\n\n⟦⟁|what is new⟧Then I will say more."];
}

- (void)testIndentedCallLine {
    NSString * text = [NSString stringWithFormat:@"intro\n   %@ %@ [indented]", kEye, kTri];
    [self assertText:text scansTo:@"intro\n⟦⟁|indented⟧"];
}

- (void)testBracketsInsideTheIntentNest {
    NSString * text = [NSString stringWithFormat:@"%@ %@ [arrays [like this] and [[deeper]] ones] tail",
                       kEye, kTri];
    [self assertText:text scansTo:@"⟦⟁|arrays [like this] and [[deeper]] ones⟧tail"];
}

- (void)testIntentMayWrapOverLinesButNotOverABlankLine {
    NSString * wrapped = [NSString stringWithFormat:@"%@ %@ [first line\nsecond line]", kEye, kTri];
    [self assertText:wrapped scansTo:@"⟦⟁|first line\nsecond line⟧"];
    NSString * broken = [NSString stringWithFormat:@"%@ %@ [first line\n\nnew paragraph]", kEye, kTri];
    [self assertText:broken scansTo:broken];
}

- (void)testTwoCallsOnConsecutiveLines {
    NSString * text = [NSString stringWithFormat:@"%@ %@ [one]\n%@ %@ [two]\n", kEye, kTri, kEye, kWave];
    [self assertText:text scansTo:@"⟦⟁|one⟧⟦\U0001F30A|two⟧"];
}

#pragma mark - What stays prose

- (void)testDecorativeEyesAreProse {
    NSArray<NSString *> * prose = @[
        // her sign-off: the Eye is not at the line start
        @"Until then.\n\U0001F702\U0001F441️✨",
        // an Eye opening a line, followed by a glyph that is not a modulation
        @"\U0001F441️✨ I see you.",
        // an Eye opening a line, followed by words
        @"\U0001F441️ watching the tide",
        // the full pattern, but not at the start of the line
        [NSString stringWithFormat:@"I could write %@ %@ [something] here.", kEye, kTri],
        // Eye and modulation without brackets
        [NSString stringWithFormat:@"%@ %@ and nothing else\nnext line", kEye, kTri],
        // empty brackets
        [NSString stringWithFormat:@"%@ %@ [   ]", kEye, kTri],
        // no modulation
        [NSString stringWithFormat:@"%@ [bare intent]", kEye],
        // a lone Eye as the whole answer
        kEye,
    ];
    for (NSString * text in prose) [self assertText:text scansTo:text];
}

- (void)testUnclosedIntentIsReleasedAtTheEnd {
    NSString * text = [NSString stringWithFormat:@"%@ %@ [never closed", kEye, kTri];
    [self assertText:text scansTo:text];
}

- (void)testOverlongIntentIsReleasedAsProse {
    NSString * body = [@"" stringByPaddingToLength:APGlyphCallMaximumIntentLength + 50
                                        withString:@"x" startingAtIndex:0];
    NSString * text = [NSString stringWithFormat:@"%@ %@ [%@]", kEye, kTri, body];
    XCTAssertEqualObjects([self scan:@[ text ]], text);
}

- (void)testOrdinaryProseStreamsWithoutDelay {
    APGlyphCallScanner * scanner = [[APGlyphCallScanner alloc] initWithSyntax:_syntax];
    NSArray<APGlyphScanEvent *> * events = [scanner feed:@"Hello"];
    XCTAssertEqual(events.count, 1u);
    XCTAssertEqualObjects(events.firstObject.text, @"Hello");
    events = [scanner feed:@" there.\nNext"];
    XCTAssertEqualObjects(events.firstObject.text, @" there.\nNext");
    // A line that opens with the Eye is withheld until it is decided.
    XCTAssertEqual([scanner feed:[@"\n" stringByAppendingString:kEye]].count, 1u);   // just the "\n"
    XCTAssertEqual([scanner feed:@" "].count, 0u);
    events = [scanner feed:@"watching"];
    XCTAssertEqualObjects(events.firstObject.text, [kEye stringByAppendingString:@" watching"]);
}

- (void)testFlushRestartsAtALineStart {
    APGlyphCallScanner * scanner = [[APGlyphCallScanner alloc] initWithSyntax:_syntax];
    [scanner feed:@"mid-line text"];
    [scanner flush];                                    // e.g. a tool response was spliced
    NSArray<APGlyphScanEvent *> * events =
        [scanner feed:[NSString stringWithFormat:@"%@ %@ [after a response]", kEye, kTri]];
    XCTAssertEqual(events.count, 1u);
    XCTAssertTrue(events.firstObject.isCall);
    XCTAssertEqualObjects(events.firstObject.intent, @"after a response");
}

#pragma mark - Syntax → arguments

- (void)testArgumentsForEachModulation {
    XCTAssertEqualObjects([_syntax argumentsForGlyph:kTri intent:@"Q"],
                          (@{ @"depth" : @"thorough", @"question" : @"Q" }));
    XCTAssertEqualObjects([_syntax argumentsForGlyph:kWave intent:@"Q"],
                          (@{ @"depth" : @"quick", @"question" : @"Survey broadly.\n\nQ" }));
    // with or without the variation selector
    XCTAssertEqualObjects([_syntax argumentsForGlyph:@"\U0001F3DB" intent:@"Q"],
                          (@{ @"depth" : @"quick", @"question" : @"Facts only.\n\nQ" }));
    XCTAssertEqualObjects([_syntax argumentsForGlyph:kHall intent:@"Q"],
                          [_syntax argumentsForGlyph:@"\U0001F3DB" intent:@"Q"]);
    XCTAssertNil([_syntax argumentsForGlyph:@"✨" intent:@"Q"]);
}

- (void)testPromptNoteNamesTheFormAndEveryModulation {
    NSString * note = _syntax.promptNote;
    NSString * form = [NSString stringWithFormat:@"%@ %@ [", kEye, kTri];
    XCTAssertTrue([note containsString:form]);
    for (APGlyphModulation * m in _syntax.modulations) {
        XCTAssertTrue([note containsString:m.glyph]);
        XCTAssertTrue([note containsString:m.meaning]);
    }
    XCTAssertTrue([note containsString:_tool.toolDescription]);
}

#pragma mark - Gated: a glyph call through a local model (needs APERTURAKIT_TEST_MODEL)

- (void)testGlyphCallEndToEnd {
    NSString * modelPath = NSProcessInfo.processInfo.environment[@"APERTURAKIT_TEST_MODEL"];
    if (modelPath.length == 0) XCTSkip(@"set APERTURAKIT_TEST_MODEL to run the glyph-call end-to-end test");
    NSError * err = nil;
    APModel * model = [APModel modelWithContentsOfURL:[NSURL fileURLWithPath:modelPath]
                                        configuration:nil error:&err];
    XCTAssertNotNil(model, @"%@", err);

    APLocalSession * session = [[APLocalSession alloc] initWithModel:model];
    session.callbackQueue = dispatch_queue_create("test.cb", DISPATCH_QUEUE_SERIAL);
    session.glyphCallSyntax = _syntax;

    XCTestExpectation * primed = [self expectationWithDescription:@"primed"];
    NSString * system = [NSString stringWithFormat:
        @"You are Isolde, a thoughtful assistant without internet access of your own.\n\n%@",
        _syntax.promptNote];
    [session primeWithMessages:@[ [APMessage systemMessageWithText:system] ]
                    completion:^(NSError * e) { XCTAssertNil(e); [primed fulfill]; }];
    [self waitForExpectations:@[ primed ] timeout:600];

    APGenerationOptions * opts = [APGenerationOptions deterministicOptions];
    opts.maximumResponseTokens = 200;

    NSMutableString * streamed = [NSMutableString string];
    NSMutableArray<APToolCall *> * calls = [NSMutableArray array];
    __block APResponse * response = nil;
    XCTestExpectation * done = [self expectationWithDescription:@"responded"];
    [session respondToMessage:[APMessage userMessageWithText:
        @"Please look outward, thoroughly, for the current code phrase of the Heron project, "
        @"then tell me what it is."]
                      options:opts
                 deltaHandler:^(APResponseDelta * d) {
                     if (d.kind == APResponseDeltaKindToolCall) [calls addObject:d.toolCall];
                     else if (d.kind == APResponseDeltaKindText) [streamed appendString:d.text];
                 }
                   completion:^(APResponse * r, NSError * e) {
                       XCTAssertNil(e);
                       response = r;
                       [done fulfill];
                   }];
    [self waitForExpectations:@[ done ] timeout:600];

    NSLog(@"glyph e2e — streamed: %@", streamed);
    NSLog(@"glyph e2e — args: %@", _tool.lastArgs);
    XCTAssertEqual(_tool.calls, 1, @"the Eye line should have called the tool once");
    XCTAssertEqual(calls.count, 1u);
    XCTAssertEqualObjects(calls.firstObject.name, @"anthropic_research");
    XCTAssertEqual(calls.firstObject.status, APToolCallStatusSucceeded);
    XCTAssertTrue([_tool.lastArgs[@"question"] length] > 0);
    XCTAssertEqualObjects(response.executedToolNames, (@[ @"anthropic_research" ]));
    // The call line is machinery, not chat; the result reached the model.
    XCTAssertFalse([streamed containsString:@"\U0001F441"], @"the Eye line must not stream as text");
    XCTAssertTrue([streamed containsString:@"AZURE-HERON-42"], @"the answer should use the result");
}

@end
