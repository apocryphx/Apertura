//  APAnthropicResearchTool — `anthropic_research` as an in-process tool: forwards a
//  question to Claude (Anthropic Messages API with the server-side web search and web
//  fetch tools) and returns a collated answer with its sources. The local model asks;
//  Claude does the research on the live internet.
//
//  A direct port of research-excursion/isolde-anthropic-mcp/server.py (the MCP server
//  of the same name) — same tool name, arguments, instructions, per-depth limits and
//  source collation — so the two can be compared call for call. Differences: the
//  request is not streamed (so the output cap is 16000 tokens rather than 32000), and
//  the whole call, continuations included, runs against one deadline (`timeout`).
//
//  The question leaves this machine: every call sends it to api.anthropic.com.
#import <Foundation/Foundation.h>
#import <AperturaKit/APTool.h>

NS_ASSUME_NONNULL_BEGIN

FOUNDATION_EXPORT NSString *const APAnthropicResearchToolName;      // "anthropic_research"

@interface APAnthropicResearchTool : NSObject <APTool>

/// `apiKeyProvider` is asked on every call (the tool keeps no key); nil / empty fails
/// the call with a message the model can relay.
- (instancetype)initWithAPIKeyProvider:(NSString *_Nullable (^)(void))apiKeyProvider;

@property (copy) NSString *model;             // default "claude-opus-5-5"
@property (copy) NSString *quickEffort;       // output_config.effort for depth "quick"; default "low"
@property (copy) NSString *thoroughEffort;    // … for depth "thorough"; default "high"
/// Deadline for one call, continuations included. Default 280 s.
@property NSTimeInterval timeout;

/// The request body for one research call (`priorAssistantContent`: the paused turn's
/// content when resuming after stop_reason "pause_turn", else nil). Exposed for tests.
- (NSDictionary<NSString *, id> *)requestBodyForQuestion:(NSString *)question
                                                   depth:(NSString *)depth
                                   priorAssistantContent:(nullable NSArray *)priorAssistantContent;

/// The tool result for a decoded Messages response: the text blocks joined, a
/// truncation note at the output limit, then "Sources:" from the text's citations —
/// or, when the text carries none, "Sources consulted:" from what was fetched and
/// searched (at most 12). A refusal or an empty answer becomes a sentence saying so.
+ (NSString *)answerFromResponse:(NSDictionary<NSString *, id> *)response;

- (instancetype)init NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END
