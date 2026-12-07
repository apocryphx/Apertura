//  APAnthropicResearchToolTests — the request body and the answer collation of the
//  in-process anthropic_research tool, without the network. Expectations follow
//  research-excursion/isolde-anthropic-mcp/server.py, which this tool ports.
#import <XCTest/XCTest.h>
#import <AperturaKit/AperturaKit.h>

@interface APAnthropicResearchToolTests : XCTestCase
@end

@implementation APAnthropicResearchToolTests

- (APAnthropicResearchTool *)toolWithKey:(NSString *)key {
    return [[APAnthropicResearchTool alloc] initWithAPIKeyProvider:^NSString * { return key; }];
}

- (void)testToolIdentityMatchesTheMCPServer {
    APAnthropicResearchTool * tool = [self toolWithKey:@"k"];
    XCTAssertEqualObjects(tool.name, @"anthropic_research");
    XCTAssertEqualObjects(tool.parameterSchema[@"required"], (@[ @"question" ]));
    XCTAssertNotNil(tool.parameterSchema[@"properties"][@"depth"]);
    XCTAssertEqual(tool.timeout, 280);
}

- (void)testQuickRequestBody {
    NSDictionary * body = [[self toolWithKey:@"k"] requestBodyForQuestion:@"What is new?"
                                                                    depth:@"quick"
                                                    priorAssistantContent:nil];
    XCTAssertEqualObjects(body[@"model"], @"claude-opus-5-5");
    XCTAssertEqualObjects(body[@"output_config"], (@{ @"effort" : @"low" }));
    XCTAssertEqualObjects(body[@"fallbacks"], @"default");
    XCTAssertEqualObjects(body[@"messages"], (@[ @{ @"role" : @"user", @"content" : @"What is new?" } ]));
    XCTAssertEqualObjects(body[@"tools"], (@[
        @{ @"type" : @"web_search_20260209", @"name" : @"web_search", @"max_uses" : @4 },
        @{ @"type" : @"web_fetch_20260209", @"name" : @"web_fetch", @"max_uses" : @2 } ]));
    XCTAssertTrue([body[@"system"] containsString:@"Be concise"]);
    // Sampling parameters and thinking configuration are not sent (rejected on this model).
    XCTAssertNil(body[@"temperature"]);
    XCTAssertNil(body[@"thinking"]);
    XCTAssertTrue([NSJSONSerialization isValidJSONObject:body]);
}

- (void)testThoroughRequestBodyAndContinuation {
    APAnthropicResearchTool * tool = [self toolWithKey:@"k"];
    tool.thoroughEffort = @"xhigh";
    NSArray * paused = @[ @{ @"type" : @"server_tool_use", @"id" : @"srvtoolu_1",
                             @"name" : @"web_search", @"input" : @{ @"query" : @"q" } } ];
    NSDictionary * body = [tool requestBodyForQuestion:@"Q" depth:@" Thorough "
                                 priorAssistantContent:paused];
    XCTAssertEqualObjects(body[@"output_config"], (@{ @"effort" : @"xhigh" }));
    XCTAssertEqualObjects(body[@"tools"][0][@"max_uses"], @10);
    XCTAssertEqualObjects(body[@"tools"][1][@"max_uses"], @6);
    XCTAssertTrue([body[@"system"] containsString:@"Be comprehensive"]);
    // pause_turn: the partial assistant turn is re-sent, with no extra user message.
    XCTAssertEqualObjects(body[@"messages"], (@[ @{ @"role" : @"user", @"content" : @"Q" },
                                                 @{ @"role" : @"assistant", @"content" : paused } ]));
}

- (void)testAnswerWithCitationsListsEachSourceOnce {
    NSDictionary * response = @{ @"stop_reason" : @"end_turn", @"content" : @[
        @{ @"type" : @"server_tool_use", @"name" : @"web_search" },
        @{ @"type" : @"text", @"text" : @"First finding. ",
           @"citations" : @[ @{ @"url" : @"https://a.example/1", @"title" : @"Alpha" } ] },
        @{ @"type" : @"text", @"text" : @"Second finding.",
           @"citations" : @[ @{ @"url" : @"https://a.example/1", @"title" : @"Alpha" },
                             @{ @"url" : @"https://b.example/2" } ] },
    ] };
    XCTAssertEqualObjects([APAnthropicResearchTool answerFromResponse:response],
        @"First finding. Second finding.\n\nSources:\n"
        @"1. Alpha — https://a.example/1\n2. https://b.example/2 — https://b.example/2");
}

- (void)testAnswerWithoutCitationsListsWhatWasConsulted {
    NSMutableArray * results = [NSMutableArray array];
    for (int i = 0; i < 20; i++)
        [results addObject:@{ @"type" : @"web_search_result",
                              @"url" : [NSString stringWithFormat:@"https://s.example/%d", i],
                              @"title" : [NSString stringWithFormat:@"Result %d", i] }];
    NSDictionary * response = @{ @"stop_reason" : @"end_turn", @"content" : @[
        @{ @"type" : @"web_search_tool_result", @"content" : results },
        // a failed search carries an error OBJECT, not a list
        @{ @"type" : @"web_search_tool_result",
           @"content" : @{ @"type" : @"web_search_tool_result_error", @"error_code" : @"max_uses_exceeded" } },
        @{ @"type" : @"web_fetch_tool_result",
           @"content" : @{ @"type" : @"web_fetch_result", @"url" : @"https://f.example/page" } },
        @{ @"type" : @"text", @"text" : @"\n\nThe answer.\n" },
    ] };
    NSString * answer = [APAnthropicResearchTool answerFromResponse:response];
    NSArray<NSString *> * lines = [answer componentsSeparatedByString:@"\n"];
    XCTAssertEqualObjects(lines[0], @"The answer.");
    XCTAssertEqualObjects(lines[2], @"Sources consulted:");
    XCTAssertEqualObjects(lines[3], @"1. https://f.example/page — https://f.example/page");   // fetched first
    XCTAssertEqualObjects(lines[4], @"2. Result 0 — https://s.example/0");
    XCTAssertEqual(lines.count, 3u + 12u);                                                     // capped at 12
}

- (void)testRefusalEmptyAndTruncatedAnswers {
    XCTAssertEqualObjects([APAnthropicResearchTool answerFromResponse:
                           (@{ @"stop_reason" : @"refusal", @"content" : @[] })],
                          @"Claude declined to research this question.");
    XCTAssertEqualObjects([APAnthropicResearchTool answerFromResponse:
                           (@{ @"stop_reason" : @"end_turn", @"content" : @[ @{ @"type" : @"text", @"text" : @"  " } ] })],
                          @"Claude returned an empty answer (stop_reason=end_turn). Try rephrasing.");
    XCTAssertEqualObjects([APAnthropicResearchTool answerFromResponse:
                           (@{ @"stop_reason" : @"max_tokens", @"content" : @[ @{ @"type" : @"text", @"text" : @"Partial" } ] })],
                          @"Partial\n\n[Answer truncated at the output limit.]");
}

- (void)testMissingKeyOrQuestionFailsWithoutANetworkCall {
    XCTestExpectation * noKey = [self expectationWithDescription:@"no key"];
    [[self toolWithKey:nil] invokeWithArguments:@{ @"question" : @"Q" }
                                     completion:^(APContent * result, NSError * error) {
        XCTAssertNil(result);
        XCTAssertTrue([error.localizedDescription containsString:@"No Anthropic API key"]);
        [noKey fulfill];
    }];
    XCTestExpectation * noQuestion = [self expectationWithDescription:@"no question"];
    [[self toolWithKey:@"k"] invokeWithArguments:@{ @"depth" : @"quick" }
                                      completion:^(APContent * result, NSError * error) {
        XCTAssertNil(result);
        XCTAssertTrue([error.localizedDescription containsString:@"needs a question"]);
        [noQuestion fulfill];
    }];
    [self waitForExpectations:@[ noKey, noQuestion ] timeout:5];
}

@end
