//
//  AperturaKitTests.m
//  AperturaKitTests
//
//  Created by Kolja Wawrowsky on 7/21/26.
//
//  Fast tests run everywhere (value types, availability pre-flight, options).
//  The end-to-end session test needs a real model and is gated by the environment:
//    APERTURAKIT_TEST_MODEL=/path/to/model.apml   (or an HF snapshot directory)
//  Byte-identity vs the engine reference path is the CLI's job (--facade-verify);
//  these tests cover the public contract.

#import <XCTest/XCTest.h>
#import <AperturaKit/AperturaKit.h>
#import "APInternal.h"   // lastResponseTokenIDsForTesting (checkpoint round-trip gate)

@interface AperturaKitTests : XCTestCase
@end

@implementation AperturaKitTests

#pragma mark - Fast: availability pre-flight

- (void)testExplicitResponseLimitIsClampedToRemainingContext {
    XCTAssertEqual(APLocalSessionResponseTokenBudget(100, 70, 10, 50), 18);
    XCTAssertEqual(APLocalSessionResponseTokenBudget(100, 70, 10, 12), 12);
    XCTAssertEqual(APLocalSessionResponseTokenBudget(100, 70, 10, 0), 18);
    XCTAssertEqual(APLocalSessionResponseTokenBudget(100, 88, 10, 1), 0);
}

- (void)testAvailabilityOfMissingModel {
    NSURL * bogus = [NSURL fileURLWithPath:@"/nonexistent/model.apml"];
    XCTAssertEqual([APModel availabilityOfModelAtURL:bogus configuration:nil], APModelNotFound);
}

- (void)testLoadOfMissingModelFailsWithError {
    NSError * err = nil;
    APModel * m = [APModel modelWithContentsOfURL:[NSURL fileURLWithPath:@"/nonexistent"]
                                    configuration:nil error:&err];
    XCTAssertNil(m);
    XCTAssertEqualObjects(err.domain, APErrorDomain);
    XCTAssertEqual(err.code, APErrorModelNotFound);
}

#pragma mark - Fast: value types

- (void)testMessageRolesAndTextRepresentation {
    APMessage * m = [APMessage userMessageWithText:@"hello"];
    XCTAssertEqual(m.role, APRoleUser);
    XCTAssertEqual(m.content.count, 1u);
    XCTAssertEqual(m.content.firstObject.kind, APContentKindText);
    XCTAssertEqualObjects(m.textRepresentation, @"hello");

    APMessage * multi = [APMessage messageWithRole:APRoleSystem
                                           content:@[ [APContent textContent:@"a"],
                                                      [APContent textContent:@"b"] ]];
    XCTAssertEqualObjects(multi.textRepresentation, @"ab");
}

- (void)testGenerationOptionsDefaultsAndDeterminism {
    APGenerationOptions * chat = [APGenerationOptions defaultOptions];
    XCTAssertGreaterThan(chat.temperature, 0);
    APGenerationOptions * det = [APGenerationOptions deterministicOptions];
    XCTAssertEqual(det.temperature, 0);
    APGenerationOptions * copy = [det copy];
    copy.maximumResponseTokens = 7;
    XCTAssertEqual(det.maximumResponseTokens, 0);   // copy is independent
    XCTAssertEqual(det.maximumReasoningTokens, 0);  // single budget by default
    copy.maximumReasoningTokens = 9;
    XCTAssertEqual(((APGenerationOptions *) [copy copy]).maximumReasoningTokens, 9);
}

/// Split budget: the reasoning cap closes the thought channel and the turn still answers;
/// the answer cap then bounds the answer alone. Needs APERTURAKIT_TEST_MODEL.
- (void)testReasoningBudgetClosesTheThoughtAndTheAnswerFollows {
    NSString * modelPath = NSProcessInfo.processInfo.environment[@"APERTURAKIT_TEST_MODEL"];
    if (modelPath.length == 0) XCTSkip(@"set APERTURAKIT_TEST_MODEL to run the split-budget test");
    NSError * err = nil;
    APModel * model = [APModel modelWithContentsOfURL:[NSURL fileURLWithPath:modelPath]
                                        configuration:nil error:&err];
    XCTAssertNotNil(model, @"%@", err);

    APLocalSession * session = [[APLocalSession alloc] initWithModel:model];
    session.callbackQueue = dispatch_queue_create("test.cb", DISPATCH_QUEUE_SERIAL);
    session.reasoningEnabled = YES;

    XCTestExpectation * primed = [self expectationWithDescription:@"primed"];
    [session primeWithMessages:@[ [APMessage systemMessageWithText:@"You are a careful assistant."] ]
                    completion:^(NSError * e) { XCTAssertNil(e); [primed fulfill]; }];
    [self waitForExpectations:@[ primed ] timeout:600];

    APGenerationOptions * opts = [APGenerationOptions deterministicOptions];
    opts.maximumReasoningTokens = 24;
    opts.maximumResponseTokens = 40;

    __block NSInteger thoughtTokens = 0, answerTokens = 0;
    NSMutableString * answer = [NSMutableString string];
    __block APResponse * response = nil;
    XCTestExpectation * done = [self expectationWithDescription:@"responded"];
    [session respondToMessage:[APMessage userMessageWithText:
        @"Think step by step, at length, about how many primes lie below 200, then write a "
        @"long essay about each of them."]
                      options:opts
                 deltaHandler:^(APResponseDelta * d) {
                     if (d.isThought) thoughtTokens += d.tokenCount;
                     else if (d.kind == APResponseDeltaKindText) { answerTokens += d.tokenCount; [answer appendString:d.text]; }
                 }
                   completion:^(APResponse * r, NSError * e) {
                       XCTAssertNil(e);
                       response = r;
                       [done fulfill];
                   }];
    [self waitForExpectations:@[ done ] timeout:600];

    NSLog(@"split budget — thought %ld tokens, answer %ld tokens: %@",
          (long) thoughtTokens, (long) answerTokens, answer);
    XCTAssertGreaterThan(thoughtTokens, 0, @"the model should have reasoned");
    XCTAssertLessThanOrEqual(thoughtTokens, 24);
    XCTAssertGreaterThan(answer.length, 0u, @"the answer must follow the closed thought");
    XCTAssertLessThanOrEqual(answerTokens, 40);
    XCTAssertEqual(response.finishReason, APFinishReasonMaxTokens);
}

- (void)testModelConfigurationDefaults {
    APModelConfiguration * c = [APModelConfiguration defaultConfiguration];
    XCTAssertEqual(c.headBits, 8);                  // quality-first default
    XCTAssertEqual(c.prefillChunkLength, -1);       // engine per-model default (roadmap P5)
    XCTAssertFalse(c.instrumented);
}

#pragma mark - Fast: remote backend contract (no network, no key)

- (void)testGoogleSessionPrimeIsInstantAndIgnoresCacheURL {
    APGoogleSession * s = [[APGoogleSession alloc] initWithModelName:@"gemma-4-31b-it"
                                                      apiKeyProvider:^NSString * { return nil; }];
    dispatch_queue_t cbq = dispatch_queue_create("test.google.cb", DISPATCH_QUEUE_SERIAL);
    s.callbackQueue = cbq;
    XCTestExpectation * primed = [self expectationWithDescription:@"primed"];
    NSURL * bogusCache = [NSURL fileURLWithPath:@"/nonexistent/snapshot.safetensors"];
    [s primeWithMessages:@[ [APMessage systemMessageWithText:@"persona"],
                            [APMessage userMessageWithText:@"seed"] ]
                cacheURL:bogusCache
              completion:^(NSError * e) { XCTAssertNil(e); [primed fulfill]; }];
    [self waitForExpectations:@[ primed ] timeout:10];
    XCTAssertEqual(s.transcript.count, 2u);            // prime messages recorded
    XCTAssertFalse(s.lastPrimeRestoredFromSnapshot);   // cacheURL is a local-only hint
    XCTAssertEqual(s.contextTokenCount, 0);            // no request made yet
}

- (void)testGoogleSessionRespondWithoutKeyFails {
    APGoogleSession * s = [[APGoogleSession alloc] initWithModelName:@"gemma-4-31b-it"
                                                      apiKeyProvider:^NSString * { return nil; }];
    dispatch_queue_t cbq = dispatch_queue_create("test.google.cb2", DISPATCH_QUEUE_SERIAL);
    s.callbackQueue = cbq;
    XCTestExpectation * done = [self expectationWithDescription:@"responded"];
    [s respondToMessage:[APMessage userMessageWithText:@"hello"] options:nil
           deltaHandler:nil
             completion:^(APResponse * r, NSError * e) {
                 XCTAssertNil(r);
                 XCTAssertEqualObjects(e.domain, APErrorDomain);
                 XCTAssertEqual(e.code, APErrorMissingAPIKey);
                 [done fulfill];
             }];
    [self waitForExpectations:@[ done ] timeout:10];
    XCTAssertEqual(s.transcript.count, 0u);            // failed turn leaves no transcript
}

#pragma mark - Gated: end-to-end session (needs APERTURAKIT_TEST_MODEL)

- (void)testSessionEndToEnd {
    NSString * modelPath = NSProcessInfo.processInfo.environment[@"APERTURAKIT_TEST_MODEL"];
    if (modelPath.length == 0) {
        XCTSkip(@"set APERTURAKIT_TEST_MODEL to run the end-to-end session test");
    }
    NSError * err = nil;
    APModel * model = [APModel modelWithContentsOfURL:[NSURL fileURLWithPath:modelPath]
                                        configuration:nil error:&err];
    XCTAssertNotNil(model, @"%@", err);

    APLocalSession * session = [[APLocalSession alloc] initWithModel:model];
    dispatch_queue_t cbq = dispatch_queue_create("test.cb", DISPATCH_QUEUE_SERIAL);
    session.callbackQueue = cbq;

    XCTestExpectation * primed = [self expectationWithDescription:@"primed"];
    [session primeWithMessages:@[ [APMessage systemMessageWithText:
        @"You are a terse assistant. Answer in one short sentence."] ]
                    completion:^(NSError * e) { XCTAssertNil(e); [primed fulfill]; }];
    [self waitForExpectations:@[ primed ] timeout:600];

    APGenerationOptions * opts = [APGenerationOptions deterministicOptions];
    opts.maximumResponseTokens = 48;

    NSMutableString * streamed = [NSMutableString string];
    __block APResponse * response = nil;
    XCTestExpectation * done = [self expectationWithDescription:@"responded"];
    [session respondToMessage:[APMessage userMessageWithText:@"What is the capital of France?"]
                      options:opts
                 deltaHandler:^(APResponseDelta * d) { [streamed appendString:d.text]; }
                   completion:^(APResponse * r, NSError * e) {
                       XCTAssertNil(e);
                       response = r;
                       [done fulfill];
                   }];
    [self waitForExpectations:@[ done ] timeout:600];

    XCTAssertNotNil(response);
    XCTAssertEqual(response.message.role, APRoleAssistant);
    XCTAssertGreaterThan(response.message.textRepresentation.length, 0u);
    XCTAssertGreaterThan(streamed.length, 0u);
    XCTAssertTrue(response.finishReason == APFinishReasonEndOfTurn ||
                  response.finishReason == APFinishReasonMaxTokens);
    XCTAssertGreaterThan(response.stats.decodeTokensPerSecond, 0);
    XCTAssertEqual(session.transcript.count, 3u);   // system + user + assistant
    XCTAssertGreaterThan(session.contextTokenCount, 0);
}

#pragma mark - Fast: visual-token budget option

- (void)testVisualTokenBudgetDefaultsCopyAndValidation {
    XCTAssertEqual(APVisualTokenBudgetDefault, 280);
    XCTAssertEqual([APGenerationOptions defaultOptions].visualTokenBudget, 280);
    XCTAssertEqual([APGenerationOptions deterministicOptions].visualTokenBudget, 280);
    XCTAssertEqualObjects(APGenerationOptions.supportedVisualTokenBudgets, (@[ @70, @140, @280, @560, @1120 ]));
    for (NSNumber * b in APGenerationOptions.supportedVisualTokenBudgets)
        XCTAssertTrue([APGenerationOptions isSupportedVisualTokenBudget:b.integerValue]);
    XCTAssertFalse([APGenerationOptions isSupportedVisualTokenBudget:0]);
    XCTAssertFalse([APGenerationOptions isSupportedVisualTokenBudget:300]);
    APGenerationOptions * o = [APGenerationOptions deterministicOptions];
    o.visualTokenBudget = 560;
    XCTAssertEqual(((APGenerationOptions *) [o copy]).visualTokenBudget, 560);
}

#pragma mark - Gated: image input on the local backend (needs a vision-capable APERTURAKIT_TEST_MODEL)

// Token counts per budget for the 640x400 fixture picture: the HF processor's
// num_soft_tokens_per_image (Tools/generate_budget_fixtures.py) + boi/eoi.
- (void)testImageTokenCountPerBudget {
    NSString * modelPath = NSProcessInfo.processInfo.environment[@"APERTURAKIT_TEST_MODEL"];
    if (modelPath.length == 0) XCTSkip(@"set APERTURAKIT_TEST_MODEL");
    NSURL * modelURL = [NSURL fileURLWithPath:modelPath];
    if (![APModel modelAtURLHasVisionTower:modelURL]) XCTSkip(@"APERTURAKIT_TEST_MODEL has no vision tower");
    NSError * err = nil;
    APModel * model = [APModel modelWithContentsOfURL:modelURL configuration:nil error:&err];
    XCTAssertNotNil(model, @"%@", err);
    NSDictionary<NSNumber *, NSNumber *> * expected = @{ @70: @60, @140: @126, @280: @273, @560: @522, @1120: @1092 };
    for (NSNumber * b in expected)
        XCTAssertEqual([model imageTokenCountForPixelSize:CGSizeMake(640, 400) budget:b.integerValue],
                       expected[b].integerValue + 2, @"budget %@", b);
    XCTAssertEqual([model imageTokenCountForPixelSize:CGSizeMake(640, 400)], 273 + 2);
    XCTAssertEqual([model imageTokenCountForPixelSize:CGSizeMake(640, 400) budget:300], 0);
}

// The picture is described at 70 and at 560 soft tokens, and the context grows by the
// predicted prompt size (the budget's token count rides the turn delta).
- (void)testLocalSessionDescribesAnImageAtOtherBudgets {
    NSString * modelPath = NSProcessInfo.processInfo.environment[@"APERTURAKIT_TEST_MODEL"];
    if (modelPath.length == 0) XCTSkip(@"set APERTURAKIT_TEST_MODEL");
    NSURL * modelURL = [NSURL fileURLWithPath:modelPath];
    if (![APModel modelAtURLHasVisionTower:modelURL]) XCTSkip(@"APERTURAKIT_TEST_MODEL has no vision tower");
    NSString * png = [[[NSString stringWithUTF8String:__FILE__] stringByDeletingLastPathComponent]
        stringByAppendingPathComponent:@"../aptransformerTests/Fixtures/fixtures_vision_e2b.png"];
    NSData * bytes = [NSData dataWithContentsOfFile:png.stringByStandardizingPath];
    NSError * err = nil;
    APModel * model = [APModel modelWithContentsOfURL:modelURL configuration:nil error:&err];
    XCTAssertNotNil(model, @"%@", err);
    NSURL * dir = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:
                   [NSString stringWithFormat:@"APImageBudget-%@", NSUUID.UUID.UUIDString]]];
    APFileStore * store = [[APFileStore alloc] initWithDirectoryURL:dir];
    APImage * image = [store storeImageData:bytes originalName:@"shapes.png" error:&err];
    XCTAssertNotNil(image, @"%@", err);

    for (NSNumber * budget in @[ @70, @560 ]) {
        APLocalSession * session = [[APLocalSession alloc] initWithModel:model];
        session.callbackQueue = dispatch_queue_create("test.cb", DISPATCH_QUEUE_SERIAL);
        APMessage * user = [APMessage messageWithRole:APRoleUser content:@[
            [APContent imageContent:image],
            [APContent textContent:@"Describe this picture in one sentence."] ]];
        APGenerationOptions * opts = [APGenerationOptions deterministicOptions];
        opts.maximumResponseTokens = 48;
        opts.visualTokenBudget = budget.integerValue;
        __block APResponse * response = nil;
        XCTestExpectation * done = [self expectationWithDescription:@"responded"];
        [session respondToMessage:user options:opts deltaHandler:^(APResponseDelta * d) {}
                       completion:^(APResponse * r, NSError * e) { XCTAssertNil(e); response = r; [done fulfill]; }];
        [self waitForExpectations:@[ done ] timeout:900];
        NSString * answer = response.message.textRepresentation.lowercaseString;
        NSLog(@"[image test, budget %@] answer: %@", budget, answer);
        BOOL saw = NO;
        for (NSString * cue in @[ @"red", @"circle", @"blue", @"rectangle", @"green", @"triangle", @"gradient" ])
            if ([answer containsString:cue]) { saw = YES; break; }
        XCTAssertTrue(saw, @"budget %@: %@", budget, answer);
        NSInteger imageTokens = [model imageTokenCountForPixelSize:image.pixelSize budget:budget.integerValue];
        XCTAssertGreaterThanOrEqual(session.contextTokenCount, imageTokens, @"budget %@", budget);
        XCTAssertLessThan(session.contextTokenCount, imageTokens + 48 + 64, @"budget %@: prompt larger than predicted", budget);
    }
    // An unsupported budget fails the turn before any pixels are read.
    APLocalSession * bad = [[APLocalSession alloc] initWithModel:model];
    APGenerationOptions * opts = [APGenerationOptions deterministicOptions];
    opts.visualTokenBudget = 300;
    XCTestExpectation * failed = [self expectationWithDescription:@"rejected"];
    [bad respondToMessage:[APMessage messageWithRole:APRoleUser content:@[ [APContent imageContent:image] ]]
                  options:opts deltaHandler:^(APResponseDelta * d) {}
               completion:^(APResponse * r, NSError * e) {
                   XCTAssertEqual(e.code, APErrorInvalidMessage); XCTAssertNil(r); [failed fulfill]; }];
    [self waitForExpectations:@[ failed ] timeout:60];
    [NSFileManager.defaultManager removeItemAtURL:dir error:nil];
}

// The repo's vision fixture picture (a gradient with a red disc, a blue box and a green
// triangle) goes through APFileStore -> APMessage -> APLocalSession. The PyTorch reference
// describes it as "a large red circle, a blue rectangle, and a green ..." (Tools/
// generate_vision_fixtures.py); the assertion is that the model saw the picture at all —
// at least one of the shapes or colours must be named.
- (void)testLocalSessionDescribesAnImage {
    NSString * modelPath = NSProcessInfo.processInfo.environment[@"APERTURAKIT_TEST_MODEL"];
    if (modelPath.length == 0) {
        XCTSkip(@"set APERTURAKIT_TEST_MODEL to run the image end-to-end test");
    }
    NSURL * modelURL = [NSURL fileURLWithPath:modelPath];
    if (![APModel modelAtURLHasVisionTower:modelURL]) {
        XCTSkip(@"APERTURAKIT_TEST_MODEL has no vision tower");
    }
    NSString * png = [[[NSString stringWithUTF8String:__FILE__] stringByDeletingLastPathComponent]
        stringByAppendingPathComponent:@"../aptransformerTests/Fixtures/fixtures_vision_e2b.png"];
    NSData * bytes = [NSData dataWithContentsOfFile:png.stringByStandardizingPath];
    XCTAssertNotNil(bytes, @"fixture picture missing: %@", png);

    NSError * err = nil;
    APModel * model = [APModel modelWithContentsOfURL:modelURL configuration:nil error:&err];
    XCTAssertNotNil(model, @"%@", err);
    XCTAssertTrue(model.hasVisionTower);
    XCTAssertEqual([model imageTokenCountForPixelSize:CGSizeMake(640, 400)], 273 + 2);

    NSURL * dir = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:
                   [NSString stringWithFormat:@"APImageTest-%@", NSUUID.UUID.UUIDString]]];
    APFileStore * store = [[APFileStore alloc] initWithDirectoryURL:dir];
    APImage * image = [store storeImageData:bytes originalName:@"shapes.png" error:&err];
    XCTAssertNotNil(image, @"%@", err);

    APLocalSession * session = [[APLocalSession alloc] initWithModel:model];
    XCTAssertTrue(session.acceptsImageContent);
    session.callbackQueue = dispatch_queue_create("test.cb", DISPATCH_QUEUE_SERIAL);

    APMessage * user = [APMessage messageWithRole:APRoleUser content:@[
        [APContent imageContent:image],
        [APContent textContent:@"Describe this picture in one sentence."] ]];
    APGenerationOptions * opts = [APGenerationOptions deterministicOptions];
    opts.maximumResponseTokens = 48;
    __block APResponse * response = nil;
    XCTestExpectation * done = [self expectationWithDescription:@"responded"];
    [session respondToMessage:user options:opts
                 deltaHandler:^(APResponseDelta * d) {}
                   completion:^(APResponse * r, NSError * e) {
                       XCTAssertNil(e); response = r; [done fulfill];
                   }];
    [self waitForExpectations:@[ done ] timeout:900];

    NSString * answer = response.message.textRepresentation.lowercaseString;
    NSLog(@"[image test] answer: %@", answer);
    BOOL sawPicture = NO;
    for (NSString * cue in @[ @"red", @"circle", @"blue", @"rectangle", @"green", @"triangle", @"gradient" ])
        if ([answer containsString:cue]) { sawPicture = YES; break; }
    XCTAssertTrue(sawPicture, @"the answer does not mention the picture: %@", answer);
    XCTAssertGreaterThan(session.contextTokenCount, 273);   // the soft tokens are in context
    [NSFileManager.defaultManager removeItemAtURL:dir error:nil];
}

#pragma mark - Gated: session checkpoint round-trip (needs APERTURAKIT_TEST_MODEL)

// The device-checkpoint license to exist: a session restored from checkpoint must
// continue TOKEN-IDENTICALLY to the same session had it never quit. Session A primes,
// takes one turn, checkpoints; A then continues live (the control). Session B restores
// the checkpoint and takes the same second turn — the two second-turn token streams
// must be equal (restore is byte-identical, greedy is deterministic).
- (void)testSessionCheckpointRoundTrip {
    NSString * modelPath = NSProcessInfo.processInfo.environment[@"APERTURAKIT_TEST_MODEL"];
    if (modelPath.length == 0) {
        XCTSkip(@"set APERTURAKIT_TEST_MODEL to run the checkpoint round-trip test");
    }
    NSError * err = nil;
    APModel * model = [APModel modelWithContentsOfURL:[NSURL fileURLWithPath:modelPath]
                                        configuration:nil error:&err];
    XCTAssertNotNil(model, @"%@", err);

    APGenerationOptions * opts = [APGenerationOptions deterministicOptions];
    opts.maximumResponseTokens = 32;
    APMessage * sys   = [APMessage systemMessageWithText:
        @"You are a terse assistant. Answer in one short sentence."];
    APMessage * turn1 = [APMessage userMessageWithText:@"What is the capital of France?"];
    APMessage * turn2 = [APMessage userMessageWithText:@"And of Italy?"];
    NSUUID * sid = [NSUUID UUID];
    dispatch_queue_t cbq = dispatch_queue_create("test.cb", DISPATCH_QUEUE_SERIAL);

    id (^respond)(APLocalSession *, APMessage *) = ^id (APLocalSession * s, APMessage * m) {
        XCTestExpectation * done = [self expectationWithDescription:@"responded"];
        __block APResponse * response = nil;
        [s respondToMessage:m options:opts deltaHandler:^(APResponseDelta * d) {}
                 completion:^(APResponse * r, NSError * e) {
                     XCTAssertNil(e); response = r; [done fulfill];
                 }];
        [self waitForExpectations:@[ done ] timeout:600];
        return response;
    };

    // Session A: prime, one turn, checkpoint, then continue live (control).
    APLocalSession * a = [[APLocalSession alloc] initWithModel:model];
    a.callbackQueue = cbq;
    XCTestExpectation * primed = [self expectationWithDescription:@"primed"];
    [a primeWithMessages:@[ sys ] completion:^(NSError * e) { XCTAssertNil(e); [primed fulfill]; }];
    [self waitForExpectations:@[ primed ] timeout:600];
    (void) respond(a, turn1);

    NSArray<APMessage *> * transcriptAtCheckpoint = a.transcript;   // system + user + assistant
    NSInteger posAtCheckpoint = a.contextTokenCount;
    XCTAssertTrue([a saveCheckpointForSessionID:sid]);
    XCTAssertEqualObjects([APLocalSession checkpointedSessionIDForModel:model], sid);

    APResponse * control = respond(a, turn2);
    NSArray<NSNumber *> * controlIds = [a lastResponseTokenIDsForTesting];

    // Session B: fresh, restore, same second turn.
    APLocalSession * b = [[APLocalSession alloc] initWithModel:model];
    b.callbackQueue = cbq;
    XCTestExpectation * restored = [self expectationWithDescription:@"restored"];
    [b restoreCheckpointForSessionID:sid messages:transcriptAtCheckpoint
                          completion:^(NSError * e) { XCTAssertNil(e); [restored fulfill]; }];
    [self waitForExpectations:@[ restored ] timeout:600];
    XCTAssertEqual(b.contextTokenCount, posAtCheckpoint);
    XCTAssertEqual(b.transcript.count, transcriptAtCheckpoint.count);

    APResponse * replay = respond(b, turn2);
    NSArray<NSNumber *> * replayIds = [b lastResponseTokenIDsForTesting];

    XCTAssertEqualObjects(replayIds, controlIds,
        @"restored continuation diverged from the live session");
    XCTAssertEqualObjects(replay.message.textRepresentation, control.message.textRepresentation);

    // A restore under the wrong session id must refuse.
    APLocalSession * c = [[APLocalSession alloc] initWithModel:model];
    c.callbackQueue = cbq;
    XCTestExpectation * refused = [self expectationWithDescription:@"refused"];
    [c restoreCheckpointForSessionID:[NSUUID UUID] messages:transcriptAtCheckpoint
                          completion:^(NSError * e) { XCTAssertNotNil(e); [refused fulfill]; }];
    [self waitForExpectations:@[ refused ] timeout:600];

    [APLocalSession removeDeviceCheckpoint];
    XCTAssertNil([APLocalSession checkpointedSessionIDForModel:model]);
}

#pragma mark - M1: transcript codec, seed, checkpoint URLs

- (void)testTranscriptRoundTrip {
    NSArray<APMessage *> * messages = @[
        [APMessage systemMessageWithText:@"persona"],
        [APMessage userMessageWithText:@"hello — with ümläuts and 🜂"],
        [APMessage assistantMessageWithText:@"reply\nwith lines"],
    ];
    NSData * data = [APTranscript dataFromMessages:messages];
    XCTAssertNotNil(data);
    int16_t version = 0;
    NSArray<APMessage *> * back = [APTranscript messagesFromData:data version:&version];
    XCTAssertEqual(version, APTranscriptCurrentSchemaVersion);
    XCTAssertEqual(back.count, messages.count);
    for (NSUInteger i = 0; i < messages.count; ++i) {
        XCTAssertEqual(back[i].role, messages[i].role);
        XCTAssertEqualObjects(back[i].textRepresentation, messages[i].textRepresentation);
    }
    // Deterministic bytes: identical transcripts encode identically.
    XCTAssertEqualObjects(data, [APTranscript dataFromMessages:back]);
}

- (void)testTranscriptToleratesUnknownRolesAndKinds {
    NSString * doc = @"{\"version\":9,\"messages\":["
        "{\"role\":\"user\",\"content\":[{\"kind\":\"text\",\"text\":\"kept\"}]},"
        "{\"role\":\"oracle\",\"content\":[{\"kind\":\"text\",\"text\":\"dropped\"}]},"
        "{\"role\":\"assistant\",\"content\":[{\"kind\":\"hologram\",\"text\":\"skipped\"},"
                                            "{\"kind\":\"text\",\"text\":\"kept too\"}]}]}";
    int16_t version = 0;
    NSArray<APMessage *> * back =
        [APTranscript messagesFromData:[doc dataUsingEncoding:NSUTF8StringEncoding]
                               version:&version];
    XCTAssertEqual(version, 9);              // the WRITER's version, preserved
    XCTAssertEqual(back.count, 2);           // unknown role dropped
    XCTAssertEqualObjects(back[1].textRepresentation, @"kept too");  // unknown kind skipped
}

- (void)testGenerationOptionsCopyCarriesSeed {
    APGenerationOptions * o = [APGenerationOptions defaultOptions];
    o.seed = 0xC0FFEEULL;
    APGenerationOptions * c = [o copy];
    XCTAssertEqual(c.seed, 0xC0FFEEULL);
    XCTAssertEqual([APGenerationOptions defaultOptions].seed, 0ULL);  // default unchanged
}

- (void)testCheckpointURLDerivation {
    // Device wrappers and URL forms agree; sidecar swaps the extension.
    NSURL * dev = [APLocalSession deviceCheckpointURL];
    XCTAssertEqualObjects(dev.pathExtension, @"safetensors");
    NSURL * url = [NSURL fileURLWithPath:@"/tmp/checkpoints/ABC-123.safetensors"];
    // No public sidecar accessor for arbitrary URLs on the session; removal of a
    // never-written checkpoint must be a no-op rather than an error.
    XCTAssertNoThrow([APLocalSession removeCheckpointAtURL:url]);
}

- (void)testMemoryBankPublicSurfaceAndRoundTrip {
    APMemoryBank * bank = [[APMemoryBank alloc] init];
    XCTAssertEqual(bank.stones.count, 0u);
    XCTAssertEqual(bank.activeStoneIdentifiers.count, 0u);
    XCTAssertEqual(bank.activeTokenCount, 0);
    XCTAssertEqual(bank.ropeMode, APMemoryRoPEModeNoPE);
    XCTAssertTrue(bank.telemetryEnabled);
    XCTAssertFalse([bank setPinned:YES forStoneID:@"missing"]);
    XCTAssertFalse([bank setBeta:-1.0f forStoneID:@"missing"]);
    XCTAssertFalse([bank summonStoneID:@"missing"]);

    bank.ropeMode = APMemoryRoPEModeVirtualPast;
    bank.virtualBase = 128;
    XCTAssertEqual(bank.ropeMode, APMemoryRoPEModeVirtualPast);
    XCTAssertEqual(bank.virtualBase, 128);

    NSURL * tmp = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:
        [NSString stringWithFormat:@"apkit-membank-%@.safetensors", NSUUID.UUID.UUIDString]]];
    NSError * err = nil;
    XCTAssertTrue([bank saveToURL:tmp error:&err], @"save failed: %@", err);
    APMemoryBank * loaded = [APMemoryBank bankWithContentsOfURL:tmp error:&err];
    XCTAssertNotNil(loaded, @"load failed: %@", err);
    XCTAssertEqual(loaded.stones.count, 0u);
    APMemoryTelemetry * tel = [loaded telemetrySnapshot];
    XCTAssertEqual(tel.layers.count, 0u);
    [NSFileManager.defaultManager removeItemAtURL:tmp error:nil];
}

- (void)testMultiSyntaxGlyphScannerAndPalimpsestKey {
    APMemoryBank * bank = [[APMemoryBank alloc] init];
    APGlyphCallSyntax * key = [APMemoryBank keySyntaxWithBankProvider:^APMemoryBank * {
        return bank;
    }];
    XCTAssertEqualObjects(key.trigger, @"🗝️");
    XCTAssertTrue([key.promptNote containsString:@"Palimpsest Bank"]);

    // Second syntax (The Eye) alongside The Key in one multi-syntax scanner.
    APGlyphCallSyntax * eye = [APGlyphCallSyntax
        syntaxWithTrigger:@"👁️" tool:key.tool textArgument:@"question"
              modulations:@[
        [APGlyphModulation modulationWithGlyph:@"⟁" meaning:@"look" arguments:@{ @"depth" : @"thorough" } framing:nil]
    ]];
    APGlyphCallScanner * scanner = [[APGlyphCallScanner alloc] initWithSyntaxes:@[ eye, key ]];

    NSString * stream =
        @"Thinking aloud.\n"
        @"🗝️ 🌀 [David van Eyssen]\n"
        @"Prose in the middle with decorative 🗝️ and 👁️.\n"
        @"👁️ ⟁ [optogenetics]\n"
        @"🗝️ 🏛️ [index]\n"
        @"Done.";
    NSMutableArray<APGlyphScanEvent *> * calls = [NSMutableArray array];
    NSMutableString * prose = [NSMutableString string];
    // Feed in small chunks to stress incremental boundary handling.
    for (NSUInteger i = 0; i < stream.length; i += 3) {
        NSUInteger len = MIN((NSUInteger)3, stream.length - i);
        for (APGlyphScanEvent * e in [scanner feed:[stream substringWithRange:NSMakeRange(i, len)]]) {
            if (e.isCall) [calls addObject:e];
            else if (e.text) [prose appendString:e.text];
        }
    }
    for (APGlyphScanEvent * e in [scanner flush]) {
        if (e.isCall) [calls addObject:e];
        else if (e.text) [prose appendString:e.text];
    }

    XCTAssertEqual(calls.count, 3u);
    XCTAssertEqual(calls[0].syntax, key);
    XCTAssertEqualObjects(calls[0].intent, @"David van Eyssen");
    XCTAssertEqualObjects([key argumentsForGlyph:calls[0].glyph intent:calls[0].intent][@"action"], @"summon");
    XCTAssertEqual(calls[1].syntax, eye);
    XCTAssertEqualObjects(calls[1].intent, @"optogenetics");
    XCTAssertEqual(calls[2].syntax, key);
    XCTAssertEqualObjects([key argumentsForGlyph:calls[2].glyph intent:calls[2].intent][@"action"], @"index");
    XCTAssertTrue([prose containsString:@"decorative 🗝️ and 👁️"]);
    XCTAssertFalse([prose containsString:@"David van Eyssen"]);

    // Invoke the Key tool for index / mirror / summon / release on an empty bank.
    NSString *(^invokeKey)(NSString *, NSString *) = ^NSString *(NSString * glyph, NSString * intent) {
        __block NSString * out = nil;
        NSDictionary * args = [key argumentsForGlyph:glyph intent:intent];
        [key.tool invokeWithArguments:args completion:^(APContent * res, NSError * err) {
            XCTAssertNil(err);
            out = res.text;
        }];
        return out;
    };
    XCTAssertTrue([invokeKey(@"🏛️", @"index") containsString:@"empty"]);
    XCTAssertTrue([invokeKey(@"⟁", @"mirror") containsString:@"Verithrae Mirror"]);
    XCTAssertTrue([invokeKey(@"🌀", @"David") containsString:@"No stone"]);
    XCTAssertTrue([invokeKey(@"🌊", @"all") containsString:@"Released all summoned"]);
}

@end
