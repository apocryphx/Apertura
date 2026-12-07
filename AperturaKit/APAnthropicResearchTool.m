//  APAnthropicResearchTool — see header. Raw HTTPS (there is no Anthropic SDK for
//  Objective-C): POST /v1/messages, API version 2026-10-21.
#import "APAnthropicResearchTool.h"
#import "APError.h"

NSString * const APAnthropicResearchToolName = @"anthropic_research";

static NSString * const kEndpoint   = @"https://api.anthropic.com/v1/messages";
static NSString * const kAPIVersion = @"2026-10-21";
// fallbacks:"default" — a request declined by the model's safety classifiers is re-run
// server-side on Anthropic's recommended fallback model instead of coming back refused.
static NSString * const kFallbackBeta = @"server-side-fallback-2026-07-01";
static const NSInteger kMaxContinuations = 5;
static const NSInteger kMaxConsulted = 12;
static const NSInteger kMaxOutputTokens = 16000;   // not streamed: stay inside HTTP timeouts

static NSString * const kInstructions =
    @"You are a research assistant answering on behalf of another AI that has no "
    @"internet access. Search the web when the question benefits from current or "
    @"verifiable information. Return a self-contained, well-organized answer in "
    @"plain prose. State uncertainty honestly rather than guessing. Do not ask "
    @"follow-up questions — give the best complete answer you can.";

static NSError * apResearchError(NSString * text) {
    return [NSError errorWithDomain:APErrorDomain code:APErrorToolFailed
                           userInfo:@{ NSLocalizedDescriptionKey : text }];
}

static NSString * apString(id value) {
    return [value isKindOfClass:NSString.class] ? value : nil;
}

@implementation APAnthropicResearchTool {
    NSString * (^_apiKeyProvider)(void);
    NSURLSession * _urlSession;
}

- (instancetype)initWithAPIKeyProvider:(NSString * (^)(void))apiKeyProvider {
    if ((self = [super init])) {
        _apiKeyProvider = [apiKeyProvider copy];
        _model = @"claude-opus-5-5";
        _quickEffort = @"low";
        _thoroughEffort = @"high";
        _timeout = 280;
        _urlSession = [NSURLSession sessionWithConfiguration:
                       NSURLSessionConfiguration.ephemeralSessionConfiguration];
    }
    return self;
}

#pragma mark - APTool

- (NSString *)name { return APAnthropicResearchToolName; }

- (NSString *)toolDescription {
    return @"Ask Claude (Anthropic) to research a question on the live internet and return a "
           @"collated answer with sources. Use this for anything needing current information, "
           @"facts you are unsure about, or topics beyond your training data.";
}

- (NSDictionary<NSString *, id> *)parameterSchema {
    return @{ @"type" : @"object",
              @"properties" : @{
                  @"question" : @{ @"type" : @"string",
                                   @"description" : @"a complete, self-contained question" },
                  @"depth" : @{ @"type" : @"string", @"enum" : @[ @"quick", @"thorough" ],
                                @"description" : @"quick (default, fast) or thorough (slower, comprehensive)" } },
              @"required" : @[ @"question" ] };
}

- (void)invokeWithArguments:(NSDictionary<NSString *, id> *)arguments
                 completion:(void (^)(APContent *, NSError *))completion {
    NSString * question = [apString(arguments[@"question"]) ?: apString(arguments[@"_raw"]) ?: @""
        stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    NSString * depth = apString(arguments[@"depth"]) ?: @"quick";
    if (question.length == 0) {
        completion(nil, apResearchError(@"anthropic_research needs a question")); return;
    }
    NSString * key = _apiKeyProvider ? _apiKeyProvider() : nil;
    if (key.length == 0) {
        completion(nil, apResearchError(@"No Anthropic API key is available to Apertura, so the "
                                        @"research request could not be sent.")); return;
    }
    [self sendQuestion:question depth:depth key:key prior:nil continuation:0
              deadline:[NSDate dateWithTimeIntervalSinceNow:self.timeout] completion:completion];
}

#pragma mark - Request

- (NSDictionary<NSString *, id> *)requestBodyForQuestion:(NSString *)question
                                                   depth:(NSString *)depth
                                   priorAssistantContent:(NSArray *)prior {
    const BOOL thorough = [[depth stringByTrimmingCharactersInSet:
                            NSCharacterSet.whitespaceAndNewlineCharacterSet].lowercaseString
                           isEqualToString:@"thorough"];
    NSString * style = thorough
        ? @"Be comprehensive: cover the main findings, context, and any notable "
          @"disagreement between sources."
        : @"Be concise: a few paragraphs at most, leading with the direct answer.";
    // Server-side tools can pause after their iteration limit; resume by re-sending the
    // partial assistant turn (no extra user message).
    NSMutableArray * messages = [NSMutableArray arrayWithObject:
                                 @{ @"role" : @"user", @"content" : question }];
    if (prior) [messages addObject:@{ @"role" : @"assistant", @"content" : prior }];
    return @{
        @"model" : self.model,
        @"max_tokens" : @(kMaxOutputTokens),
        @"system" : [NSString stringWithFormat:@"%@ %@", kInstructions, style],
        @"output_config" : @{ @"effort" : thorough ? self.thoroughEffort : self.quickEffort },
        @"tools" : @[
            @{ @"type" : @"web_search_20260209", @"name" : @"web_search",
               @"max_uses" : @(thorough ? 10 : 4) },
            @{ @"type" : @"web_fetch_20260209", @"name" : @"web_fetch",
               @"max_uses" : @(thorough ? 6 : 2) } ],
        @"messages" : messages,
        @"fallbacks" : @"default",
    };
}

- (void)sendQuestion:(NSString *)question depth:(NSString *)depth key:(NSString *)key
               prior:(NSArray *)prior continuation:(NSInteger)continuation
            deadline:(NSDate *)deadline
          completion:(void (^)(APContent *, NSError *))completion {
    const NSTimeInterval remaining = deadline.timeIntervalSinceNow;
    if (remaining < 1) {
        completion(nil, apResearchError([NSString stringWithFormat:
            @"The research request did not finish within %.0f seconds.", self.timeout])); return;
    }
    NSMutableURLRequest * request = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:kEndpoint]];
    request.HTTPMethod = @"POST";
    request.timeoutInterval = remaining;
    [request setValue:@"application/json" forHTTPHeaderField:@"content-type"];
    [request setValue:key forHTTPHeaderField:@"x-api-key"];
    [request setValue:kAPIVersion forHTTPHeaderField:@"anthropic-version"];
    [request setValue:kFallbackBeta forHTTPHeaderField:@"anthropic-beta"];
    request.HTTPBody = [NSJSONSerialization dataWithJSONObject:
        [self requestBodyForQuestion:question depth:depth priorAssistantContent:prior]
                                                       options:0 error:nil];

    [[_urlSession dataTaskWithRequest:request
                    completionHandler:^(NSData * data, NSURLResponse * urlResponse, NSError * error) {
        if (error) {
            NSString * what = error.code == NSURLErrorTimedOut
                ? [NSString stringWithFormat:@"The research request did not finish within %.0f seconds.",
                   self.timeout]
                : [NSString stringWithFormat:@"The research request failed: %@", error.localizedDescription];
            completion(nil, apResearchError(what)); return;
        }
        id json = data.length ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        NSDictionary * body = [json isKindOfClass:NSDictionary.class] ? json : nil;
        const NSInteger status = [urlResponse isKindOfClass:NSHTTPURLResponse.class]
            ? ((NSHTTPURLResponse *) urlResponse).statusCode : 0;
        if (status != 200 || !body) {
            NSDictionary * apiError = [body[@"error"] isKindOfClass:NSDictionary.class] ? body[@"error"] : nil;
            completion(nil, apResearchError([NSString stringWithFormat:
                @"The research request failed (HTTP %ld%@%@): %@", (long) status,
                apString(apiError[@"type"]) ? @", " : @"", apString(apiError[@"type"]) ?: @"",
                apString(apiError[@"message"]) ?: @"no further detail"]));
            return;
        }
        NSArray * content = [body[@"content"] isKindOfClass:NSArray.class] ? body[@"content"] : nil;
        if ([apString(body[@"stop_reason"]) isEqualToString:@"pause_turn"]
            && content.count && continuation < kMaxContinuations) {
            [self sendQuestion:question depth:depth key:key prior:content
                  continuation:continuation + 1 deadline:deadline completion:completion];
            return;
        }
        completion([APContent textContent:[APAnthropicResearchTool answerFromResponse:body]], nil);
    }] resume];
}

#pragma mark - Collation

+ (NSString *)answerFromResponse:(NSDictionary<NSString *, id> *)response {
    NSString * stopReason = apString(response[@"stop_reason"]) ?: @"";
    if ([stopReason isEqualToString:@"refusal"]) return @"Claude declined to research this question.";

    NSArray * content = [response[@"content"] isKindOfClass:NSArray.class] ? response[@"content"] : @[];
    NSMutableString * answer = [NSMutableString string];
    NSMutableArray<NSArray<NSString *> *> * sources = [NSMutableArray array];   // [title, url]
    NSMutableSet<NSString *> * seen = [NSMutableSet set];
    for (NSDictionary * block in content) {
        if (![block isKindOfClass:NSDictionary.class] ||
            ![apString(block[@"type"]) isEqualToString:@"text"]) continue;
        [answer appendString:apString(block[@"text"]) ?: @""];
        NSArray * citations = [block[@"citations"] isKindOfClass:NSArray.class] ? block[@"citations"] : @[];
        for (NSDictionary * citation in citations) {
            NSString * url = [citation isKindOfClass:NSDictionary.class] ? apString(citation[@"url"]) : nil;
            if (!url.length || [seen containsObject:url]) continue;
            [seen addObject:url];
            [sources addObject:@[ apString(citation[@"title"]) ?: url, url ]];
        }
    }
    NSString * text = [answer stringByTrimmingCharactersInSet:
                       NSCharacterSet.whitespaceAndNewlineCharacterSet];
    if (text.length == 0)
        return [NSString stringWithFormat:
                @"Claude returned an empty answer (stop_reason=%@). Try rephrasing.", stopReason];
    NSMutableString * out = [text mutableCopy];
    if ([stopReason isEqualToString:@"max_tokens"])
        [out appendString:@"\n\n[Answer truncated at the output limit.]"];

    NSString * heading = @"Sources";
    if (sources.count == 0) {
        // With dynamic filtering, results are often read through code execution and the
        // text carries no citations: list what was fetched (first) and searched.
        heading = @"Sources consulted";
        NSMutableArray * fetched = [NSMutableArray array];
        for (NSDictionary * block in content) {
            if (![block isKindOfClass:NSDictionary.class]) continue;
            NSString * type = apString(block[@"type"]);
            id inner = block[@"content"];
            if ([type isEqualToString:@"web_fetch_tool_result"] && [inner isKindOfClass:NSDictionary.class]) {
                NSString * url = apString(inner[@"url"]);
                if (url.length && ![seen containsObject:url]) {
                    [seen addObject:url];
                    [fetched insertObject:@[ url, url ] atIndex:0];
                }
            } else if ([type isEqualToString:@"web_search_tool_result"] && [inner isKindOfClass:NSArray.class]) {
                for (NSDictionary * result in (NSArray *) inner) {
                    NSString * url = [result isKindOfClass:NSDictionary.class] ? apString(result[@"url"]) : nil;
                    if (!url.length || [seen containsObject:url]) continue;
                    [seen addObject:url];
                    [sources addObject:@[ apString(result[@"title"]) ?: url, url ]];
                }
            }
        }
        [sources insertObjects:fetched atIndexes:
         [NSIndexSet indexSetWithIndexesInRange:NSMakeRange(0, fetched.count)]];
        if (sources.count > kMaxConsulted)
            [sources removeObjectsInRange:NSMakeRange(kMaxConsulted, sources.count - kMaxConsulted)];
    }
    if (sources.count) {
        [out appendFormat:@"\n\n%@:", heading];
        [sources enumerateObjectsUsingBlock:^(NSArray<NSString *> * source, NSUInteger i, BOOL * stop) {
            [out appendFormat:@"\n%lu. %@ — %@", (unsigned long) (i + 1), source[0], source[1]];
        }];
    }
    return out;
}

@end
