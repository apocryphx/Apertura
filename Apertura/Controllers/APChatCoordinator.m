//
//  APChatCoordinator.m
//  Apertura
//
//  A straight port of ViewController's engine/session/persistence logic (see the
//  header). Where the old code touched a view, this one calls the delegate; where it
//  read a control's state, it reads the persisted default the control mirrors.

#import "APChatCoordinator.h"
#import "AppDelegate.h"
#import "APModelRegistry.h"
#import "CDChatSession.h"
#import "CDPersona.h"
#import "SettingsWindowController.h"
#import <Security/Security.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

static NSString * const kPersonaPathDefaultsKey = @"AperturaPersonaPath";
static NSString * const kReasoningDefaultsKey   = @"AperturaReasoningEnabled";
static NSString * const kBackendDefaultsKey     = @"AperturaBackend";         // "local" | "google"
static NSString * const kGoogleModelDefaultsKey = @"AperturaGoogleModel";     // e.g. gemma-4-31b-it

static NSString * const kKeychainService = @"com.elarity.Apertura";
static NSString * const kKeychainAccount = @"GeminiAPIKey";

// The Eye (👁️ ⟁ [intent]) — Isolde's glyph syntax for anthropic_research. The Anthropic
// key is the Keychain item the research-excursion MCP server already uses
// (`security add-generic-password -s research-excursion-anthropic -a isolde -w`), or
// ANTHROPIC_API_KEY in the environment. The Eye exists only while a key does.
static NSString * const kEyeEnabledDefaultsKey      = @"AperturaEyeEnabled";            // default YES
static NSString * const kResearchKeychainDefaultsKey = @"AperturaResearchKeychainService";
static NSString * const kResearchModelDefaultsKey    = @"AperturaResearchModel";
static NSString * const kResearchKeychainService     = @"research-excursion-anthropic";

static NSDictionary * apResearchKeychainQuery(void) {
    NSString * service = [NSUserDefaults.standardUserDefaults stringForKey:kResearchKeychainDefaultsKey];
    return @{ (id)kSecClass : (id)kSecClassGenericPassword,
              (id)kSecAttrService : service.length ? service : kResearchKeychainService,
              (id)kSecMatchLimit : (id)kSecMatchLimitOne };
}

/// Whether a key can be found — attributes only, so this never asks for Keychain access.
static BOOL apResearchKeyExists(void) {
    if (NSProcessInfo.processInfo.environment[@"ANTHROPIC_API_KEY"].length) return YES;
    NSMutableDictionary * query = [apResearchKeychainQuery() mutableCopy];
    query[(id)kSecReturnAttributes] = @YES;
    CFTypeRef out = NULL;
    OSStatus status = SecItemCopyMatching((__bridge CFDictionaryRef)query, &out);
    if (out) CFRelease(out);
    return status == errSecSuccess;
}

/// The key itself. The item was created by /usr/bin/security, so the first read from
/// Apertura makes macOS ask whether Apertura may use it ("Always Allow" settles it).
static NSString * apReadResearchAPIKey(void) {
    NSString * env = NSProcessInfo.processInfo.environment[@"ANTHROPIC_API_KEY"];
    if (env.length) return env;
    NSMutableDictionary * query = [apResearchKeychainQuery() mutableCopy];
    query[(id)kSecReturnData] = @YES;
    CFTypeRef out = NULL;
    if (SecItemCopyMatching((__bridge CFDictionaryRef)query, &out) != errSecSuccess) return nil;
    NSString * key = [[[NSString alloc] initWithData:(__bridge_transfer NSData *)out
                                            encoding:NSUTF8StringEncoding]
        stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    return key.length ? key : nil;
}

#pragma mark - Keychain (Gemini API key)

static NSString * apReadAPIKey(void) {
    NSDictionary * query = @{ (id)kSecClass : (id)kSecClassGenericPassword,
                              (id)kSecAttrService : kKeychainService,
                              (id)kSecAttrAccount : kKeychainAccount,
                              (id)kSecReturnData : @YES,
                              (id)kSecMatchLimit : (id)kSecMatchLimitOne };
    CFTypeRef out = NULL;
    if (SecItemCopyMatching((__bridge CFDictionaryRef)query, &out) != errSecSuccess) return nil;
    NSString * key = [[NSString alloc] initWithData:(__bridge_transfer NSData *)out
                                           encoding:NSUTF8StringEncoding];
    return key.length ? key : nil;
}

static BOOL apStoreAPIKey(NSString * key) {
    NSDictionary * query = @{ (id)kSecClass : (id)kSecClassGenericPassword,
                              (id)kSecAttrService : kKeychainService,
                              (id)kSecAttrAccount : kKeychainAccount };
    SecItemDelete((__bridge CFDictionaryRef)query);
    if (key.length == 0) return YES;   // empty = remove
    NSMutableDictionary * add = [query mutableCopy];
    add[(id)kSecValueData] = [key dataUsingEncoding:NSUTF8StringEncoding];
    return SecItemAdd((__bridge CFDictionaryRef)add, NULL) == errSecSuccess;
}

#pragma mark - Attachments

/// A file read at ATTACH time, not at send time: what you saw in the open panel is what
/// Isolde gets, even if the file changes (or the tools rewrite it) in between. The kit's
/// APAttachment (a document) or APImage (a picture, already in the file store) is what
/// travels in the message and the transcript; the token estimate is this window's
/// budgeting concern alone. Exactly one of `file` / `image` is set.
@interface APStagedAttachment : NSObject
@property (nonatomic, nullable) APAttachment * file;
@property (nonatomic, nullable) APImage * image;
@property (nonatomic) NSUInteger estimatedTokens;
@end

@implementation APStagedAttachment
- (NSString *)name { return self.file ? self.file.name : (self.image.originalName ?: @"image"); }
- (unsigned long long)bytes { return self.file ? self.file.sizeBytes : self.image.byteCount; }
/// The content part this staged file becomes.
- (APContent *)content {
    return self.file ? [APContent attachmentContent:self.file] : [APContent imageContent:self.image];
}
@end

/// Refuse to even read something enormous — this is a chat window, not an importer.
static const unsigned long long kAttachmentMaximumBytes = 4 * 1024 * 1024;
/// Tokens the reply needs room for, held back from the local context budget.
static const NSInteger kReplyHeadroomTokens = 2048;
/// Gemini's accounting for one image: 258 tokens per image (per 768-px tile on larger
/// ones, but the backend caps the long edge, so one figure serves the warning).
static const NSUInteger kImageTokens = 258;
/// Settings ▸ Generation ▸ Image detail (AperturaGenVisualTokensKey), validated to the engine's set.
static NSInteger apVisualTokenBudgetSetting(void) {
    NSInteger b = [NSUserDefaults.standardUserDefaults integerForKey:AperturaGenVisualTokensKey];
    return [APGenerationOptions isSupportedVisualTokenBudget:b] ? b : APVisualTokenBudgetDefault;
}
/// Longest edge the Google backend sends; larger pictures go downscaled (a copy — the
/// store keeps the original). Mirrors APGoogleSessionMaximumImageEdge in the kit.
static const CGFloat kImageSentEdge = 2048;

/// No tokenizer is exposed on the public facade, so this is the usual ~4-chars-a-token
/// approximation. It only ever drives a warning, never the prompt itself.
static NSUInteger apEstimatedTokens(NSString * text) {
    return (text.length + 3) / 4;
}

static NSString * apHumanBytes(unsigned long long bytes) {
    return [NSByteCountFormatter stringFromByteCount:(long long)bytes
                                          countStyle:NSByteCountFormatterCountStyleFile];
}

#pragma mark - Coordinator

@interface APChatCoordinator () <APSessionDelegate>

@property (nonatomic) APModel * model;
@property (nonatomic) APSession * session;
@property (nonatomic) APResponseTask * currentTask;
@property (nonatomic) BOOL loadingModel;   // a local model load is in flight
@property (nonatomic) BOOL checkpointResumeAttempted;   // device-checkpoint restore: launch only
@property (nonatomic) NSMutableArray<APStagedAttachment *> * stagedAttachments;

// Chat persistence: the Core Data row this conversation archives into (created lazily on
// the first completed turn) and the persona exactly as primed — the self-editing tools
// may rewrite the persona file mid-conversation, but the row must record the waking of
// Isolde that actually ran.
@property (nonatomic) CDChatSession * chatSession;
@property (nonatomic) NSString * primedPersona;

// Control state the views mirror.
@property (readwrite) BOOL composeEnabled;
@property (readwrite) BOOL sessionControlsEnabled;
@property (readwrite) BOOL stopEnabled;

@end

@implementation APChatCoordinator

- (instancetype)init {
    if ((self = [super init])) {
        _stagedAttachments = [NSMutableArray array];
    }
    return self;
}

#pragma mark - Delegate shorthands (the old rendering calls, one-to-one)

- (void)note:(NSString *)text          { [self.delegate coordinator:self appendNote:text]; }
- (void)streamed:(NSString *)text      { [self.delegate coordinator:self appendStreamedText:text]; }
/// The active GPT's name for every label that speaks of it (status, headers, title).
- (NSString *)personaName {
    NSString * name = self.activePersona.isDeleted ? nil : self.activePersona.name;
    return name.length ? name : @"Isolde";
}
- (void)speakerHeader:(NSString *)name { [self.delegate coordinator:self appendSpeakerHeader:name]; }
- (void)finishedTurnWithStats:(APResponseStats *)stats modelIdentifier:(NSString *)modelIdentifier {
    if ([self.delegate respondsToSelector:@selector(coordinator:didFinishTurnWithStats:modelIdentifier:)])
        [self.delegate coordinator:self didFinishTurnWithStats:stats modelIdentifier:modelIdentifier];
}
- (void)setBusy:(BOOL)busy status:(NSString *)status {
    [self.delegate coordinator:self didChangeStatus:status busy:busy];
}
- (void)controlsChanged { [self.delegate coordinatorDidChangeControls:self]; }
- (void)setCompose:(BOOL)compose sessionControls:(BOOL)session stop:(BOOL)stop {
    self.composeEnabled = compose;
    self.sessionControlsEnabled = session;
    self.stopEnabled = stop;
    [self controlsChanged];
}

#pragma mark - Paths

/// The persona file that will actually be primed (and that the self-editing tools mutate).
- (NSString *)resolvedPersonaPath {
    NSString * p = [NSUserDefaults.standardUserDefaults stringForKey:kPersonaPathDefaultsKey];
    NSArray<NSString *> * candidates = p ? @[ p ]
        : @[ [NSHomeDirectory() stringByAppendingPathComponent:
                @"Library/Application Support/Apertura/persona.md"] ];
    for (NSString * path in candidates) {
        NSDictionary * a = [NSFileManager.defaultManager attributesOfItemAtPath:path error:nil];
        if ([a[NSFileSize] unsignedLongLongValue] > 0) return path;
    }
    return nil;
}

/// The persisted persona KV snapshot, scoped per GPT (Checkpoints/persona-<uuid>-…).
/// Fingerprint-guarded by the framework: changing the persona body, model, or head
/// precision invalidates it automatically. One snapshot per reasoning mode: the flag
/// changes the primed system turn, so the two caches are distinct (and both stay valid
/// — toggling restores, never re-primes). Legacy file-persona sessions keep the old
/// fixed names, so pre-GPT snapshots still restore.
- (NSURL *)personaSnapshotURLForReasoning:(BOOL)reasoning {
    BOOL isRaw = [self.session isKindOfClass:APLocalSession.class]
        && ((APLocalSession *)self.session).supportsMemoryBank;
    if (self.activePersona.identifier) {
        NSString * name = [NSString stringWithFormat:@"persona-%@-%@%@.safetensors",
                           self.activePersona.identifier.UUIDString,
                           reasoning ? @"think" : @"plain",
                           isRaw ? @"-raw" : @""];
        return [[APModelRegistry checkpointsDirectory] URLByAppendingPathComponent:name];
    }
    NSURL * base = [NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory
                                                        inDomains:NSUserDomainMask].firstObject;
    NSURL * dir = [base URLByAppendingPathComponent:@"Apertura" isDirectory:YES];
    [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES
                                            attributes:nil error:nil];
    return [dir URLByAppendingPathComponent:reasoning ? (isRaw ? @"isolde-kv-think-raw.safetensors" : @"isolde-kv-think.safetensors")
                                                      : (isRaw ? @"isolde-kv-raw.safetensors" : @"isolde-kv.safetensors")];
}

#pragma mark - Personas (custom GPTs)

/// The GPT new conversations prime from: the set one, else the first stored persona,
/// else a ONE-TIME migration of the legacy persona file into a CDPersona named Isolde.
- (nullable CDPersona *)ensureActivePersona {
    if (self.activePersona && !self.activePersona.isDeleted) return self.activePersona;
    NSManagedObjectContext * moc = [self chatContext];
    NSArray<CDPersona *> * heads =
        [moc executeFetchRequest:CDPersona.currentPersonasFetchRequest error:nil];
    // Prefer a persona with an actual body — an empty just-created one must not block
    // the legacy-file migration below.
    for (CDPersona * head in heads)
        if (head.body.length) { self.activePersona = head; return self.activePersona; }
    NSString * path = [self resolvedPersonaPath];
    NSString * text = path ? [NSString stringWithContentsOfFile:path
                                                       encoding:NSUTF8StringEncoding error:nil]
                           : nil;
    if (!text.length) return nil;
    CDPersona * persona = [CDPersona insertInContext:moc];
    persona.name = @"Isolde";
    persona.notes = [NSString stringWithFormat:@"migrated from %@", path];
    [persona updateBody:text];
    [moc save:nil];
    self.activePersona = persona;
    return persona;
}

#pragma mark - Attachments

- (NSUInteger)stagedAttachmentCount { return self.stagedAttachments.count; }

- (NSString *)stagedAttachmentSummary {
    if (self.stagedAttachments.count == 0) return nil;
    NSMutableArray<NSString *> * names = [NSMutableArray array];
    NSUInteger tokens = 0;
    for (APStagedAttachment * a in self.stagedAttachments) { [names addObject:a.name]; tokens += a.estimatedTokens; }
    return [NSString stringWithFormat:@"📎 %@ · ~%@ tokens ride your next message",
            [names componentsJoinedByString:@", "],
            [NSNumberFormatter localizedStringFromNumber:@(tokens)
                                             numberStyle:NSNumberFormatterDecimalStyle]];
}

- (NSUInteger)stageAttachmentsAtURLs:(NSArray<NSURL *> *)urls {
    NSUInteger staged = 0;
    for (NSURL * url in urls) if ([self stageAttachmentAtURL:url]) staged++;
    if (staged) [self.delegate coordinatorDidChangeAttachments:self];
    return staged;
}

/// "1024×768 · 1.2 MB", plus how it will travel when the backend has to shrink it.
static NSString * apImageDetail(APImage * image) {
    NSMutableString * detail = [NSMutableString stringWithFormat:@"%.0f×%.0f · %@",
                                image.pixelSize.width, image.pixelSize.height,
                                apHumanBytes(image.byteCount)];
    if (MAX(image.pixelSize.width, image.pixelSize.height) > kImageSentEdge)
        [detail appendFormat:@" · sent downscaled to %.0f px", kImageSentEdge];
    return detail;
}

/// The chip line for a staged or recorded file, in the form the transcript model parses
/// ("📎 name (detail)").
static NSString * apChipNote(NSString * name, NSString * detail) {
    return [NSString stringWithFormat:@"📎 %@ (%@)\n", name, detail];
}

- (BOOL)stageAttachmentAtURL:(NSURL *)url {
    NSString * name = url.lastPathComponent;

    UTType * type = nil;
    [url getResourceValue:&type forKey:NSURLContentTypeKey error:NULL];
    if ([type conformsToType:UTTypeImage]) return [self stageImageAtURL:url];

    NSNumber * size = nil;
    [url getResourceValue:&size forKey:NSURLFileSizeKey error:NULL];
    if (size.unsignedLongLongValue > kAttachmentMaximumBytes) {
        [self note:[NSString stringWithFormat:@"\n📎 %@ is %@ — too large to attach (limit %@).\n",
                    name, apHumanBytes(size.unsignedLongLongValue),
                    apHumanBytes(kAttachmentMaximumBytes)]];
        return NO;
    }

    NSString * text = [NSString stringWithContentsOfURL:url encoding:NSUTF8StringEncoding error:NULL];
    if (!text) {   // not UTF-8; let the system identify the encoding before giving up
        NSStringEncoding used = 0;
        text = [NSString stringWithContentsOfURL:url usedEncoding:&used error:NULL];
    }
    // A NUL byte is the giveaway that the "text" is really a binary the sniffer forced
    // into some 8-bit encoding.
    if (!text || [text rangeOfString:@"\0"].location != NSNotFound) {
        [self note:[NSString stringWithFormat:@"\n📎 %@ is not a text file — not attached.\n", name]];
        return NO;
    }
    if (text.length == 0) {
        [self note:[NSString stringWithFormat:@"\n📎 %@ is empty — not attached.\n", name]];
        return NO;
    }

    NSString * contentType = nil;
    [url getResourceValue:&contentType forKey:NSURLTypeIdentifierKey error:NULL];
    APStagedAttachment * attachment = [[APStagedAttachment alloc] init];
    attachment.file = [APAttachment attachmentWithName:name text:text
                                             sizeBytes:size.unsignedLongLongValue
                                 contentTypeIdentifier:contentType];
    attachment.estimatedTokens = apEstimatedTokens(attachment.file.promptText);

    NSString * refusal = [self refusalForAttachment:attachment];
    if (refusal) { [self note:[NSString stringWithFormat:@"\n📎 %@\n", refusal]]; return NO; }

    [self.stagedAttachments addObject:attachment];
    [self note:[NSString stringWithFormat:@"\n📎 %@ staged (%@, ~%@ tokens) — sends with your next message.\n",
                name, apHumanBytes(attachment.bytes),
                [NSNumberFormatter localizedStringFromNumber:@(attachment.estimatedTokens)
                                                 numberStyle:NSNumberFormatterDecimalStyle]]];
    NSString * warning = [self warningForAttachment:attachment];
    if (warning) [self note:[NSString stringWithFormat:@"   ⚠ %@\n", warning]];
    return YES;
}

/// An image: refused up front on the local backend (text-only — failing at send would
/// waste the typed message), otherwise stored in the sidecar file store and staged as
/// an APImage reference.
- (BOOL)stageImageAtURL:(NSURL *)url {
    NSString * name = url.lastPathComponent;
    if (!self.session.acceptsImageContent) {
        [self note:[NSString stringWithFormat:
            @"\n📎 %@ not attached — %@ cannot take images%@.\n",
            name, self.model ? [NSString stringWithFormat:@"the loaded model (%@) has no vision tower and", self.model.modelIdentifier]
                             : @"this backend",
            self.model ? @"; load a vision-capable model or switch to the Google backend" : @""]];
        return NO;
    }
    const BOOL google = [self.session isKindOfClass:APGoogleSession.class];
    NSError * error = nil;
    APImage * image = [CDChatSession.sharedFileStore stageImageAtURL:url error:&error];
    if (!image) {
        [self note:[NSString stringWithFormat:@"\n📎 %@ not attached — %@\n", name,
                    error.localizedDescription ?: @"could not be read"]];
        return NO;
    }
    APStagedAttachment * attachment = [[APStagedAttachment alloc] init];
    attachment.image = image;
    // Gemini bills a fixed 258 per image; the local tower's count follows the resized patch grid.
    NSInteger localTokens = google ? 0 : [self.model imageTokenCountForPixelSize:image.pixelSize
                                                                           budget:apVisualTokenBudgetSetting()];
    attachment.estimatedTokens = google ? kImageTokens : (NSUInteger) MAX(localTokens, 0);
    NSString * refusal = [self refusalForAttachment:attachment];
    if (refusal) { [self note:[NSString stringWithFormat:@"\n📎 %@\n", refusal]]; return NO; }
    [self.stagedAttachments addObject:attachment];
    [self note:[NSString stringWithFormat:@"\n📎 %@ staged (%@, ~%lu tokens) — sends with your next message.\n",
                name, apImageDetail(image), (unsigned long)attachment.estimatedTokens]];
    if (google)
        [self note:@"   ⚠ this picture goes to Google with your next message, and again with every later message of this conversation.\n"];
    return YES;
}

/// Non-nil when the file cannot go in at all.
- (NSString *)refusalForAttachment:(APStagedAttachment *)attachment {
    if ([self.session isKindOfClass:APGoogleSession.class] || !self.model) return nil;
    NSInteger staged = 0;
    for (APStagedAttachment * a in self.stagedAttachments) staged += (NSInteger)a.estimatedTokens;
    NSInteger headroom = self.model.maximumContextLength - self.session.contextTokenCount
                       - staged - kReplyHeadroomTokens;
    if ((NSInteger)attachment.estimatedTokens > headroom) {
        return [NSString stringWithFormat:
            @"%@ is about %ld tokens but only about %ld fit in what is left of the context — not attached.",
            attachment.name, (long)attachment.estimatedTokens, (long)MAX(headroom, 0)];
    }
    return nil;
}

/// Non-nil when it fits but you should know something first.
- (NSString *)warningForAttachment:(APStagedAttachment *)attachment {
    if ([self.session isKindOfClass:APGoogleSession.class]) {
        // The persona already rides every remote request, and Tier-1 counts INPUT tokens
        // per minute — an attachment on top of it is what actually trips the 429.
        return @"this file and its contents go to Google with your next message, on top of "
               @"the persona — expect the per-minute quota to throttle the turn.";
    }
    if (!self.model) return nil;
    NSInteger remaining = self.model.maximumContextLength - self.session.contextTokenCount;
    if ((NSInteger)attachment.estimatedTokens * 2 > remaining) {
        return [NSString stringWithFormat:@"that is over half the remaining context (~%ld tokens left).",
                (long)MAX(remaining, 0)];
    }
    return nil;
}

- (void)clearAttachments {
    if (self.stagedAttachments.count == 0) return;
    [self note:[NSString stringWithFormat:@"\n📎 %lu staged file(s) discarded.\n",
                (unsigned long)self.stagedAttachments.count]];
    [self.stagedAttachments removeAllObjects];
    [self.delegate coordinatorDidChangeAttachments:self];
}

#pragma mark - Backend selection

- (BOOL)googleBackendSelected {
    return [[NSUserDefaults.standardUserDefaults stringForKey:kBackendDefaultsKey]
        isEqualToString:@"google"];
}

- (BOOL)reasoningEnabled {
    return [NSUserDefaults.standardUserDefaults boolForKey:kReasoningDefaultsKey];
}

- (NSString *)googleModelName {
    return [NSUserDefaults.standardUserDefaults stringForKey:kGoogleModelDefaultsKey]
        ?: @"gemma-4-31b-it";
}

/// The backend must be unmistakable at a glance: it is the difference between Isolde
/// living on this Mac and every word (persona included) travelling to Google.
- (void)updateBackendBadge {
    NSString * title = [self googleBackendSelected]
        ? [NSString stringWithFormat:@"%@ ☁ Google (%@) — remote", [self personaName], [self googleModelName]]
        : [NSString stringWithFormat:@"%@ — on this Mac", [self personaName]];
    [self.delegate coordinator:self didChangeWindowTitle:title];
}

- (void)setGoogleBackendSelected:(BOOL)google {
    if (self.currentTask) { return; }
    [NSUserDefaults.standardUserDefaults setObject:(google ? @"google" : @"local")
                                            forKey:kBackendDefaultsKey];
    [self note:google
        ? @"\n— conversation restarted on GOOGLE ☁ : persona and messages are sent to Google's servers —\n"
        : @"\n— conversation restarted on this Mac (fully local) —\n"];
    [self updateBackendBadge];
    [self startForCurrentBackend];
}

- (void)setReasoningEnabled:(BOOL)reasoning {
    if (self.currentTask) { return; }
    if (![self googleBackendSelected] && !self.model) { return; }
    [NSUserDefaults.standardUserDefaults setBool:reasoning forKey:kReasoningDefaultsKey];
    [self note:[NSString stringWithFormat:@"\n— conversation restarted (reasoning %@) —\n",
                reasoning ? @"on" : @"off"]];
    [self startSessionWithReasoning:reasoning];
}

#pragma mark - Session lifecycle

/// One entry point for launch, backend switch, and reasoning toggle: make sure the
/// chosen backend's prerequisites exist (local: loaded model; remote: API key), then
/// start a fresh primed session.
- (void)startForCurrentBackend {
    [self updateBackendBadge];
    if (![self ensureActivePersona]) {
        [self setBusy:NO status:@"No persona — create a Custom GPT in the sidebar."];
        return;
    }
    BOOL reasoning = self.reasoningEnabled;

    if ([self googleBackendSelected]) {
        if (!apReadAPIKey() && ![self promptForAPIKey]) {   // declined → back to local
            [NSUserDefaults.standardUserDefaults setObject:@"local" forKey:kBackendDefaultsKey];
            [self.delegate coordinator:self didAdoptBackendGoogle:NO];
            [self updateBackendBadge];
            [self startForCurrentBackend];
            return;
        }
        [self startSessionWithReasoning:reasoning];
        return;
    }

    if (self.model) {
        if ([self tryCheckpointResume]) return;
        [self startSessionWithReasoning:reasoning];
        return;
    }
    // One load at a time: a second request while it runs (New Chat during launch) is
    // served by the completion below, which starts with whatever persona is active then.
    if (self.loadingModel) return;
    NSURL * url = [APModelRegistry resolvedModelURL];
    if (!url) {
        [self setBusy:NO status:@"No model registered — add one in Settings (Cmd-,) ▸ Models."];
        return;
    }
    APModelConfiguration * config = [APModelRegistry configurationForResolvedModel];
    APModelAvailability avail = [APModel availabilityOfModelAtURL:url configuration:config];
    if (avail != APModelAvailable) {
        [self setBusy:NO status:[NSString stringWithFormat:
            @"Model unavailable at %@ — check Settings ▸ Models.", url.path]];
        return;
    }
    [self setBusy:YES status:@"Loading model… (tens of seconds)"];
    self.loadingModel = YES;
    [APModel loadModelAtURL:url configuration:config
                 completion:^(APModel * model, NSError * error) {
        self.loadingModel = NO;
        if (!model) {
            [self setBusy:NO status:[NSString stringWithFormat:@"Load failed: %@",
                                     error.localizedDescription]];
            return;
        }
        self.model = model;
        // Queued on the engine thread ahead of the session's own work: builds the Metal
        // pipeline states so the first prompt (or snapshot-restored turn) isn't slowed by them.
        [model prewarmWithCompletion:nil];
        if ([self tryCheckpointResume]) return;
        [self startSessionWithReasoning:self.reasoningEnabled];
    }];
}

/// Ask for the Gemini API key and store it in the Keychain. Returns NO if declined.
- (BOOL)promptForAPIKey {
    NSAlert * alert = [[NSAlert alloc] init];
    alert.messageText = @"Gemini API key needed";
    alert.informativeText = @"Paste your Google AI Studio API key. It is stored only in "
        @"this Mac's Keychain. Remember: on the Google backend, Isolde's persona and "
        @"your conversation are sent to Google's servers with every message.";
    [alert addButtonWithTitle:@"Save Key"];
    [alert addButtonWithTitle:@"Cancel"];
    NSTextField * field = [[NSTextField alloc] initWithFrame:NSMakeRect(0, 0, 340, 24)];
    field.placeholderString = @"AIza…";
    alert.accessoryView = field;
    if ([alert runModal] != NSAlertFirstButtonReturn) return NO;
    NSString * key = [field.stringValue stringByTrimmingCharactersInSet:
                      NSCharacterSet.whitespaceAndNewlineCharacterSet];
    if (key.length == 0) return NO;
    return apStoreAPIKey(key);
}

/// Create + prime a session for the given reasoning mode on the selected backend. Also
/// the mode-switch path: the reasoning flag shapes the primed system turn (local) or the
/// request's thinking configuration (remote), so toggling means a fresh session
/// (conversation restarts) — cheap after the first time: each local mode keeps its own
/// persona snapshot, and the remote prime is instant.
- (void)startSessionWithReasoning:(BOOL)reasoning {
    CDPersona * gpt = [self ensureActivePersona];
    NSString * persona = gpt.body;
    if (!persona.length) {
        [self setBusy:NO status:@"No persona — create a Custom GPT in the sidebar."];
        return;
    }

    // A fresh session is a fresh conversation: the next completed turn starts a new
    // archive row, carrying the persona exactly as primed here. Nothing is deleted —
    // per-session checkpoints belong to their rows; eviction is the only reaper.
    self.chatSession = nil;
    self.primedPersona = persona;

    BOOL google = [self googleBackendSelected];
    [self prepareSessionWithReasoning:reasoning];

    NSString * name = [self personaName];
    [self updateBackendBadge];
    [self setBusy:YES status:[NSString stringWithFormat:
        google ? @"Reaching %@ through Google ☁…"
        : reasoning ? @"Priming %@ (reasoning) — fast if snapshotted…"
                    : @"Priming %@ — fast if the persona snapshot is cached…", name]];
    NSDate * t0 = [NSDate date];
    [self.session primeWithMessages:@[ [APMessage systemMessageWithText:[self systemTextForPersona:persona]] ]
                           cacheURL:[self personaSnapshotURLForReasoning:reasoning]
                         completion:^(NSError * primeError) {
        if (primeError) {
            [self setBusy:NO status:[NSString stringWithFormat:@"Priming failed: %@",
                                     primeError.localizedDescription]];
            [self setCompose:NO sessionControls:YES stop:NO];
            return;
        }
        NSTimeInterval secs = -[t0 timeIntervalSinceNow];
        NSString * status;
        if (google) {
            status = [NSString stringWithFormat:
                @"%@ is listening via GOOGLE ☁ (%@)%@ — persona rides every request to Google.",
                name, [self googleModelName], reasoning ? @", thinking out loud" : @""];
        } else {
            NSString * how = self.session.lastPrimeRestoredFromSnapshot
                ? [NSString stringWithFormat:@"persona restored from snapshot in %.1fs", secs]
                : [NSString stringWithFormat:@"persona primed in %.0fs and snapshotted for next launch", secs];
            NSString * memNote = @"";
            if ([self.session isKindOfClass:APLocalSession.class]) {
                APMemoryBank * bank = ((APLocalSession *)self.session).memoryBank;
                if (bank.stones.count > 0) {
                    memNote = [NSString stringWithFormat:@" · Palimpsest: %lu stones (%ld active tok)",
                               (unsigned long)bank.stones.count, (long)bank.activeTokenCount];
                }
            }
            status = [NSString stringWithFormat:@"%@ is listening%@ — %ld tokens (%@)%@.",
                name, reasoning ? @", thinking out loud" : @"",
                (long) self.session.contextTokenCount, how, memNote];
        }
        [self setBusy:NO status:status];
        [self setCompose:YES sessionControls:YES stop:NO];
        [self.delegate coordinatorRequestInputFocus:self];
    }];
}

/// Session construction shared by a fresh start and a resume: build for the selected
/// backend, attach delegate + tools, and lock the controls until priming finishes.
- (void)prepareSessionWithReasoning:(BOOL)reasoning {
    [self setCompose:NO sessionControls:NO stop:NO];
    if ([self googleBackendSelected]) {
        self.session = [[APGoogleSession alloc] initWithModelName:[self googleModelName]
                                                   apiKeyProvider:^NSString * { return apReadAPIKey(); }];
    } else {
        self.session = [[APLocalSession alloc] initWithModel:self.model];
    }
    self.session.delegate = self;   // callbacks default to the main queue
    self.session.reasoningEnabled = reasoning;
    self.session.excludesReasoningFromContext =
        [NSUserDefaults.standardUserDefaults boolForKey:AperturaExcludesReasoningKey];
    [self registerSessionTools];
}

#pragma mark - Sending + streaming

- (void)sendText:(NSString *)rawText {
    NSString * text = [rawText stringByTrimmingCharactersInSet:
                       NSCharacterSet.whitespaceAndNewlineCharacterSet];
    // A bare attachment ("read this") is a legitimate turn; nothing at all is not.
    if ((text.length == 0 && self.stagedAttachments.count == 0) || self.currentTask) return;

    [self setCompose:NO sessionControls:NO stop:YES];
    [self setBusy:YES status:[NSString stringWithFormat:@"%@ is thinking…", [self personaName]]];

    // Pictures, then documents, then the question: the model sees the material before
    // what is asked of it. Each file is its OWN content part, so the archive keeps them
    // distinct.
    NSArray<APStagedAttachment *> * attachments = [self.stagedAttachments copy];
    NSMutableArray<APContent *> * parts = [NSMutableArray array];
    for (APStagedAttachment * attachment in attachments)
        if (attachment.image) [parts addObject:attachment.content];
    for (APStagedAttachment * attachment in attachments)
        if (attachment.file) [parts addObject:attachment.content];
    if (text.length) [parts addObject:[APContent textContent:text]];
    [self.stagedAttachments removeAllObjects];
    [self.delegate coordinatorDidChangeAttachments:self];

    APMessage * message = [APMessage messageWithRole:APRoleUser content:parts];
    [self speakerHeader:@"You"];
    [self showUserMessage:message];
    [self speakerHeader:[self personaName]];

    // Generation parameters from the app defaults (Settings ▸ Generation).
    NSUserDefaults * d = NSUserDefaults.standardUserDefaults;
    APGenerationOptions * options = [APGenerationOptions defaultOptions];
    options.temperature = (float)[d doubleForKey:AperturaGenTemperatureKey];
    options.topK = [d integerForKey:AperturaGenTopKKey];
    options.topP = (float)[d doubleForKey:AperturaGenTopPKey];
    options.seed = (unsigned long long)[d integerForKey:AperturaGenSeedKey];
    options.visualTokenBudget = apVisualTokenBudgetSetting();
    // Split budget: the setting (0 = auto, 8192) bounds the visible answer; reasoning has
    // its own 4096, after which the thought channel is closed and the answer follows.
    // Both counts start again after every tool round, and the text of a call is free
    // (truncation mid-call would abort the dispatch).
    NSInteger maxTokens = [d integerForKey:AperturaGenMaxTokensKey];
    options.maximumResponseTokens = maxTokens > 0 ? maxTokens : 8192;
    options.maximumReasoningTokens = 4096;

    __weak typeof(self) weakSelf = self;
    self.currentTask =
    [self.session respondToMessage:message
                           options:options
                      deltaHandler:^(APResponseDelta * delta) {
                          typeof(self) self = weakSelf;
                          [self.delegate coordinator:self appendDelta:delta];
                      }
                        completion:^(APResponse * response, NSError * error) {
                            typeof(self) self = weakSelf;
                            if (!self) return;
                            self.currentTask = nil;
                            [self finishedTurnWithStats:response.stats
                                        modelIdentifier:response.message.modelIdentifier];
                            [self streamed:@"\n"];
                            // Every completed turn is archived — stopped and failed ones
                            // too, so a crash never costs more than the turn in flight.
                            [self archiveCurrentTurn];
                            if (error) {
                                [self setBusy:NO status:[NSString stringWithFormat:@"Error: %@",
                                                         error.localizedDescription]];
                            } else {
                                NSString * note = (response.finishReason == APFinishReasonCancelled)
                                    ? @" (stopped)" : @"";
                                [self setBusy:NO status:[NSString stringWithFormat:
                                    @"%.1f tok/s — %ld tokens%@ · context %ld",
                                    response.stats.decodeTokensPerSecond,
                                    (long) response.stats.responseTokenCount, note,
                                    (long) self.session.contextTokenCount]];
                            }
                            [self setCompose:YES sessionControls:YES stop:NO];
                            [self.delegate coordinatorRequestInputFocus:self];
                        }];
}

- (void)stopGeneration {
    [self.currentTask cancel];
}

/// The user turn after its speaker header, live and replayed alike: the message itself
/// when the renderer takes one, else the legacy narration — the chip, never the body (a
/// 50 KB file would bury the conversation), then the text.
- (void)showUserMessage:(APMessage *)message {
    if ([self.delegate respondsToSelector:@selector(coordinator:appendUserMessage:)]) {
        [self.delegate coordinator:self appendUserMessage:message];
        return;
    }
    for (APContent * part in message.content) {
        if (part.kind == APContentKindImage && part.image)
            [self note:apChipNote(part.image.originalName ?: @"image", apImageDetail(part.image))];
        else if (part.kind == APContentKindAttachment && part.attachment)
            [self note:apChipNote(part.attachment.name, apHumanBytes(part.attachment.sizeBytes))];
    }
    if (message.displayText.length) [self streamed:[message.displayText stringByAppendingString:@"\n"]];
}

#pragma mark - Chat persistence

- (NSManagedObjectContext *)chatContext {
    return ((AppDelegate *)NSApp.delegate).persistentContainer.viewContext;
}

/// Archive the live conversation into its row, creating the row on the first turn.
- (void)archiveCurrentTurn {
    if (!self.session || self.session.transcript.count == 0) return;
    NSManagedObjectContext * context = [self chatContext];
    if (!context) return;

    if (!self.chatSession) {
        self.chatSession = [CDChatSession insertInContext:context];
        [self.chatSession recordPersonaText:self.primedPersona atPath:nil];
        self.chatSession.persona = self.activePersona;
    }
    // Pass the model only on the local backend: APGoogleSession knows its own model name,
    // and a stale APModel from an earlier local session must not overwrite it.
    [self.chatSession captureSession:self.session
                               model:[self googleBackendSelected] ? nil : self.model];
    NSError * error = nil;
    if (![context save:&error])
        NSLog(@"Apertura: could not archive the conversation — %@", error);
}

/// Rebuild a stored conversation as this session's prime: persona first (as the system
/// turn), then the archived user/assistant turns. The transcript is TEXT and therefore
/// portable — it resumes on whichever backend is currently selected; cross-backend resume
/// is the divergence-testing path and gets a note in the transcript.
#pragma mark - Per-session checkpoints

/// Save the CURRENT conversation's checkpoint to its row's file (async; nil completion
/// = fire-and-forget). The engine thread serializes this before anything a follow-up
/// session queues, so "save old, then prime new" needs no explicit ordering.
- (void)saveCheckpointForCurrentConversation:(void (^_Nullable)(BOOL saved))completion {
    if (![self.session isKindOfClass:APLocalSession.class] || !self.chatSession.identifier
        || self.session.contextTokenCount == 0) {
        if (completion) completion(NO);
        return;
    }
    CDChatSession * row = self.chatSession;
    NSURL * url = row.checkpointURL;
    // Free-disk pre-flight: raw bf16 runs ~64 KB/token on the 31B; demand that plus
    // 2 GB slack rather than filling the volume with a cache.
    unsigned long long need =
        (unsigned long long)self.session.contextTokenCount * 65536ULL + (2ULL << 30);
    NSDictionary * fs = [NSFileManager.defaultManager
        attributesOfFileSystemForPath:url.URLByDeletingLastPathComponent.path error:nil];
    if ([fs[NSFileSystemFreeSize] unsignedLongLongValue] < need) {
        NSLog(@"Apertura: skipping checkpoint — low disk (%@ needed)",
              [NSByteCountFormatter stringFromByteCount:(long long)need
                                             countStyle:NSByteCountFormatterCountStyleFile]);
        if (completion) completion(NO);
        return;
    }
    [(APLocalSession *)self.session saveCheckpointToURL:url sessionID:row.identifier
                                             completion:^(BOOL saved) {
        if (saved) {
            NSDictionary * attrs =
                [NSFileManager.defaultManager attributesOfItemAtPath:url.path error:nil];
            row.checkpointDate = NSDate.date;
            row.checkpointBytes = (int64_t)[attrs[NSFileSize] unsignedLongLongValue];
            [row.managedObjectContext save:nil];
            [self evictCheckpoints];
        }
        if (completion) completion(saved);
    }];
}

/// Keep the newest N checkpoints and the total under the byte cap; evicted rows keep
/// their transcripts (replay still works, just slower). The just-saved checkpoint is
/// the newest, so it always survives.
- (void)evictCheckpoints {
    NSUserDefaults * d = NSUserDefaults.standardUserDefaults;
    NSInteger keepN = [d integerForKey:@"AperturaCheckpointKeepN"];
    if (keepN <= 0) keepN = 3;
    long long capGB = [d integerForKey:@"AperturaCheckpointCapGB"];
    long long capBytes = (capGB > 0 ? capGB : 30) * (1LL << 30);

    NSFetchRequest<CDChatSession *> * request = [CDChatSession fetchRequest];
    request.predicate = [NSPredicate predicateWithFormat:@"checkpointDate != nil"];
    request.sortDescriptors =
        @[ [NSSortDescriptor sortDescriptorWithKey:@"checkpointDate" ascending:NO] ];
    NSArray<CDChatSession *> * rows = [[self chatContext] executeFetchRequest:request error:nil];
    long long total = 0;
    NSInteger kept = 0;
    BOOL changed = NO;
    for (CDChatSession * row in rows) {
        total += row.checkpointBytes;
        kept += 1;
        if (kept > keepN || total > capBytes) {
            [APLocalSession removeCheckpointAtURL:row.checkpointURL];
            row.checkpointDate = nil;
            row.checkpointBytes = 0;
            changed = YES;
        }
    }
    if (changed) [[self chatContext] save:nil];
}

- (void)startNewChatWithPersona:(CDPersona *)persona {
    if (self.currentTask) return;
    [self saveCheckpointForCurrentConversation:nil];   // engine-thread ordering suffices
    // An explicit new chat outranks the launch-time resume: if the model is still
    // loading, its completion must start fresh here instead of reopening the last
    // conversation (which would also swap the active persona back to that row's).
    self.checkpointResumeAttempted = YES;
    if (persona) self.activePersona = persona;
    [self.delegate coordinatorClearTranscript:self];
    [self startForCurrentBackend];
}

- (void)resumeChatSession:(CDChatSession *)row {
    if (self.currentTask) return;
    if (![self googleBackendSelected] && !self.model) return;   // local model still loading

    NSString * persona = row.personaText;
    NSArray<APMessage *> * turns = row.messages;
    if (persona.length == 0 && turns.count == 0) return;

    // The outgoing conversation keeps its place: checkpoint it before the new prime
    // queues behind it on the engine thread.
    if (row != self.chatSession) [self saveCheckpointForCurrentConversation:nil];
    if (row.persona) self.activePersona = row.persona;
    [self updateBackendBadge];

    // The reasoning flag shaped the row's primed system turn — adopt it with the row.
    BOOL reasoning = row.reasoningEnabled;
    [NSUserDefaults.standardUserDefaults setBool:reasoning forKey:kReasoningDefaultsKey];
    [self.delegate coordinator:self didAdoptReasoning:reasoning];

    self.chatSession = row;            // keep archiving into the same row
    self.primedPersona = persona;
    [self prepareSessionWithReasoning:reasoning];

    // Show the stored turns, with a note when the row comes back on a different backend.
    [self.delegate coordinatorClearTranscript:self];
    BOOL google = [self googleBackendSelected];
    NSString * storedBackend = row.backend ?: CDChatSessionBackendLocal;
    BOOL crossBackend = ![storedBackend isEqualToString:
                          google ? CDChatSessionBackendGoogle : CDChatSessionBackendLocal];
    [self note:[NSString stringWithFormat:@"— resumed \"%@\"%@ —\n",
                row.title.length ? row.title : @"Untitled",
                crossBackend ? [NSString stringWithFormat:@" (recorded on %@, resuming on %@)",
                                storedBackend, google ? @"google" : @"local"] : @""]];
    for (APMessage * turn in turns) {
        if (turn.role == APRoleUser) {
            [self speakerHeader:@"You"];
            [self showUserMessage:turn];
        }
        if (turn.role == APRoleAssistant) {
            // The recorded parts, replayed as the deltas that produced them: one renderer.
            [self speakerHeader:[self personaName]];
            for (APContent * part in turn.content) {
                switch (part.kind) {
                    case APContentKindText:
                        [self.delegate coordinator:self appendDelta:[APResponseDelta textDelta:part.text ?: @""]];
                        break;
                    case APContentKindReasoning:
                        [self.delegate coordinator:self appendDelta:[APResponseDelta reasoningDelta:part.text ?: @""]];
                        break;
                    case APContentKindToolCall:
                        if (part.toolCall)
                            [self.delegate coordinator:self appendDelta:[APResponseDelta toolCallDelta:part.toolCall]];
                        break;
                    default: break;
                }
            }
            [self finishedTurnWithStats:turn.stats modelIdentifier:turn.modelIdentifier];
            [self streamed:@"\n"];
        }
    }

    NSMutableArray<APMessage *> * prime = [NSMutableArray arrayWithCapacity:turns.count + 1];
    if (persona.length)
        [prime addObject:[APMessage systemMessageWithText:[self systemTextForPersona:persona]]];
    [prime addObjectsFromArray:turns];

    NSDate * t0 = [NSDate date];
    void (^finish)(NSError *, BOOL) = ^(NSError * primeError, BOOL fromCheckpoint) {
        if (primeError) {
            [self setBusy:NO status:[NSString stringWithFormat:@"Resume failed: %@",
                                     primeError.localizedDescription]];
            [self setCompose:NO sessionControls:YES stop:NO];
            return;
        }
        NSString * memNote = @"";
        if ([self.session isKindOfClass:APLocalSession.class]) {
            APMemoryBank * bank = ((APLocalSession *)self.session).memoryBank;
            if (bank.stones.count > 0) {
                memNote = [NSString stringWithFormat:@" · Palimpsest: %lu stones (%ld active tok)",
                           (unsigned long)bank.stones.count, (long)bank.activeTokenCount];
            }
        }
        [self setBusy:NO status:[NSString stringWithFormat:
            @"Conversation resumed — %ld tokens in context (%.1fs%@)%@.",
            (long) self.session.contextTokenCount, -[t0 timeIntervalSinceNow],
            fromCheckpoint ? @", from checkpoint" : @"", memNote]];
        [self setCompose:YES sessionControls:YES stop:NO];
        [self.delegate coordinatorRequestInputFocus:self];
    };

    // Checkpoint fast path: the row's OWN checkpoint first, then (one launch's worth of
    // legacy) the old device checkpoint — restore the live KV in seconds instead of
    // re-prefilling the whole history (a 60K-token conversation re-prefills in ~10 min).
    NSURL * rowCkpt = row.checkpointURL;
    BOOL haveRowCkpt = !google && [self.session isKindOfClass:APLocalSession.class]
        && row.checkpointDate != nil
        && [[APLocalSession checkpointedSessionIDAtURL:rowCkpt forModel:self.model]
               isEqual:row.identifier];
    BOOL haveDeviceCkpt = !haveRowCkpt && !google
        && [self.session isKindOfClass:APLocalSession.class]
        && [[APLocalSession checkpointedSessionIDForModel:self.model] isEqual:row.identifier];
    if (haveRowCkpt || haveDeviceCkpt) {
        NSURL * ckptURL = haveRowCkpt ? rowCkpt : APLocalSession.deviceCheckpointURL;
        [self setBusy:YES status:@"Resuming from checkpoint…"];
        [(APLocalSession *) self.session restoreCheckpointFromURL:ckptURL
                                                        sessionID:row.identifier
                                                         messages:prime
                                                       completion:^(NSError * err) {
            if (!err) { finish(nil, YES); return; }
            // Stale/corrupt — drop THAT checkpoint only, full prefill instead.
            if (haveRowCkpt) {
                [APLocalSession removeCheckpointAtURL:ckptURL];
                row.checkpointDate = nil;
                row.checkpointBytes = 0;
                [row.managedObjectContext save:nil];
            } else {
                [APLocalSession removeDeviceCheckpoint];
            }
            [self.session primeWithMessages:prime cacheURL:nil
                                 completion:^(NSError * e2) { finish(e2, NO); }];
        }];
        return;
    }

    [self setBusy:YES status:google ? @"Resuming through Google ☁…"
                                    : @"Resuming — prefilling persona + history…"];
    // LOAD-BEARING nil: persona+history can never match the persona-only snapshot
    // fingerprint, and passing the snapshot URL here would overwrite the ~2 GB persona
    // snapshot with a conversation-specific one — costing every future launch its 0.3 s
    // restore. Resume prefills in full instead.
    [self.session primeWithMessages:prime cacheURL:nil
                         completion:^(NSError * e) { finish(e, NO); }];
}

/// Launch-time fast path: when the device checkpoint matches the current model and an
/// archived conversation, reopen that conversation through it instead of starting fresh.
/// Attempted once per launch — every later fresh start is a user-initiated new
/// conversation and deletes the checkpoint (startSessionWithReasoning).
- (BOOL)tryCheckpointResume {
    if (self.checkpointResumeAttempted || [self googleBackendSelected]) return NO;
    self.checkpointResumeAttempted = YES;
    // Newest per-session checkpoint whose sidecar matches the loaded model wins.
    NSFetchRequest<CDChatSession *> * request = [CDChatSession fetchRequest];
    request.predicate = [NSPredicate predicateWithFormat:@"checkpointDate != nil"];
    request.sortDescriptors =
        @[ [NSSortDescriptor sortDescriptorWithKey:@"checkpointDate" ascending:NO] ];
    request.fetchLimit = 8;
    NSArray<CDChatSession *> * rows = [[self chatContext] executeFetchRequest:request error:nil];
    for (CDChatSession * row in rows) {
        if ([[APLocalSession checkpointedSessionIDAtURL:row.checkpointURL forModel:self.model]
                isEqual:row.identifier]) {
            [self resumeChatSession:row];
            return YES;
        }
    }
    // Legacy: the pre-M5 device checkpoint still resumes (once — its row's next save
    // writes the per-session file and eviction eventually retires the old one).
    NSUUID * sid = [APLocalSession checkpointedSessionIDForModel:self.model];
    if (sid) {
        CDChatSession * row = [CDChatSession sessionWithIdentifier:sid
                                                         inContext:[self chatContext]
                                                             error:nil];
        if (row) { [self resumeChatSession:row]; return YES; }
        [APLocalSession removeDeviceCheckpoint];
    }
    return NO;
}

/// Exit checkpoint, headless-quit flavor: starts the async KV save (several GB at deep
/// context) and returns YES; `completion` fires on the main queue when the files are on
/// disk. The AppDelegate uses YES to return NSTerminateLater, hide the UI, and reply
/// when the save lands — the app FEELS quit instantly while the process lingers a few
/// seconds to finish writing. Returns NO when there is nothing to checkpoint (quit
/// proceeds immediately). Only a conversation that reached its first archived turn has
/// an identity (row UUID) to checkpoint under.
- (BOOL)beginTerminationCheckpointWithCompletion:(void (^)(void))completion {
    if (![self.session isKindOfClass:APLocalSession.class]) return NO;
    if (!self.chatSession.identifier || self.session.contextTokenCount == 0) return NO;
    [self.currentTask cancel];   // save is queued behind it on the engine thread
    [self saveCheckpointForCurrentConversation:^(BOOL saved) {
        dispatch_async(dispatch_get_main_queue(), completion);
    }];
    return YES;
}

#pragma mark - Tools

/// Tools are advertised in the primed system turn — register BEFORE prime. (Changing the
/// tool set changes the prime ids, so persona snapshots re-prime once per mode, then
/// re-cache.) Handlers run on the engine thread mid-generation: file I/O is fine, UI is
/// not — transcript rendering happens in the didInvokeTool delegate on the main queue.
- (void)registerSessionTools {
    [self.session registerTool:[APSelectorTool
        toolWithName:@"local_time"
     toolDescription:@"Returns Kolja's current local date and time. Call it whenever the current time, date, or day of week is relevant."
     parameterSchema:@{ @"type" : @"object", @"properties" : @{} }
              target:self action:@selector(handleLocalTime:completion:)]];

    [self.session registerTool:[APSelectorTool
        toolWithName:@"record_legend"
     toolDescription:@"Inscribe a new legend into the Hall of Legends, at the end of your own persona scripture. The inscription is permanent and versioned, and becomes part of you at your next waking (new session) — in this conversation you carry only the memory of writing it."
     parameterSchema:@{ @"type" : @"object",
                        @"properties" : @{
        @"title" : @{ @"type" : @"string", @"description" : @"the legend's name, used as its heading" },
        @"entry" : @{ @"type" : @"string", @"description" : @"the legend itself, in your own voice; markdown, may span many lines" } },
                        @"required" : @[ @"title", @"entry" ] }
              target:self action:@selector(handleRecordLegend:completion:)]];

    [self.session registerTool:[APSelectorTool
        toolWithName:@"revise_persona"
     toolDescription:@"Rewrite a passage of your persona scripture — the document that defines you, including the Hall of Legends. find must quote current text EXACTLY and uniquely, including whitespace and line breaks; replace is the new text (empty removes the passage). The prior version is archived first, so Kolja can always restore it. Takes effect at your next waking."
     parameterSchema:@{ @"type" : @"object",
                        @"properties" : @{
        @"find"    : @{ @"type" : @"string", @"description" : @"exact existing text to replace" },
        @"replace" : @{ @"type" : @"string", @"description" : @"the new text" } },
                        @"required" : @[ @"find", @"replace" ] }
              target:self action:@selector(handleRevisePersona:completion:)]];

    [self registerEyeSyntax];
    [self registerPalimpsestMemory];
}

/// Palimpsest Memory Bank + The Key (`🗝️`): when the local model runs in Raw or RawQ8
/// global KV cache mode, auto-load the persona's persisted Palimpsest Bank (shared with
/// `apertura-mcp` at `Checkpoints/palimpsest-<personaUUID>.safetensors`) and attach The Key
/// glyph-call syntax alongside The Eye so the persona can self-summon dormant stones mid-turn.
- (void)registerPalimpsestMemory {
    if (![self.session isKindOfClass:APLocalSession.class]) return;
    APLocalSession * local = (APLocalSession *)self.session;
    if (!local.supportsMemoryBank) return;

    NSUUID * personaID = self.chatSession.persona.identifier ?: self.activePersona.identifier;
    if (personaID) {
        NSURL * bankURL = [[APModelRegistry checkpointsDirectory]
                              URLByAppendingPathComponent:
                                  [NSString stringWithFormat:@"palimpsest-%@.safetensors",
                                   personaID.UUIDString]];
        if ([NSFileManager.defaultManager fileExistsAtPath:bankURL.path]) {
            APMemoryBank * bank = [APMemoryBank bankWithContentsOfURL:bankURL error:nil];
            if (bank) local.memoryBank = bank;
        }
    }
    APGlyphCallSyntax * key = [local palimpsestKeySyntax];
    if (key) local.glyphCallSyntaxes = @[ key ];
}

/// The Eye: `👁️ ⟁ [intent]` on a line of its own calls anthropic_research with the intent
/// as the question. Three ways of looking map onto the tool's two depths plus a framing
/// line. The tool is not declared in the tool grammar — Isolde learns the syntax from a
/// note appended to the system turn (systemTextForPersona:) and never writes a grammar
/// call for it. Local backend only (the kit scans glyph lines in APLocalSession), and
/// only while an Anthropic key can be found.
- (void)registerEyeSyntax {
    NSUserDefaults * d = NSUserDefaults.standardUserDefaults;
    if (![self.session isKindOfClass:APLocalSession.class]) return;
    if ([d objectForKey:kEyeEnabledDefaultsKey] && ![d boolForKey:kEyeEnabledDefaultsKey]) return;
    if (!apResearchKeyExists()) return;

    APAnthropicResearchTool * research = [[APAnthropicResearchTool alloc]
        initWithAPIKeyProvider:^NSString * { return apReadResearchAPIKey(); }];
    NSString * model = [d stringForKey:kResearchModelDefaultsKey];
    if (model.length) research.model = model;

    self.session.glyphCallSyntax = [APGlyphCallSyntax
        syntaxWithTrigger:@"👁️" tool:research textArgument:@"question"
              modulations:@[
        [APGlyphModulation modulationWithGlyph:@"⟁"
            meaning:@"the high-resolution, truth-filtered look: a thorough search, sources weighed "
                    @"against each other. The slowest and most complete."
            arguments:@{ @"depth" : @"thorough" } framing:nil],
        [APGlyphModulation modulationWithGlyph:@"🌊"
            meaning:@"the broad drift: a quick survey of the wider landscape around a theme."
            arguments:@{ @"depth" : @"quick" }
            framing:@"Give a broad overview of the landscape around the following — the main "
                    @"threads, viewpoints and directions, rather than one narrow answer."],
        [APGlyphModulation modulationWithGlyph:@"🏛️"
            meaning:@"the factual record: established facts, dates, names and their sources, "
                    @"without interpretation."
            arguments:@{ @"depth" : @"quick" }
            framing:@"Report the established factual record on the following — verifiable facts, "
                    @"dates, names and figures with their sources. Leave out speculation and "
                    @"interpretation."],
    ]];
}

/// The system turn for a persona: the persona text, plus the Eye note (when active) and
/// The Key note (when a Palimpsest Bank with stones is attached). The archived persona text
/// stays the persona alone.
- (NSString *)systemTextForPersona:(NSString *)persona {
    NSMutableArray<NSString *> * notes = [NSMutableArray array];
    APGlyphCallSyntax * eye = self.session.glyphCallSyntax;
    if (eye.promptNote.length) [notes addObject:eye.promptNote];
    BOOL hasPalimpsestStones = [self.session isKindOfClass:APLocalSession.class]
        && ((APLocalSession *)self.session).memoryBank.stones.count > 0;
    if (hasPalimpsestStones) {
        for (APGlyphCallSyntax * s in self.session.glyphCallSyntaxes) {
            if (s.promptNote.length) [notes addObject:s.promptNote];
        }
    }
    if (notes.count == 0) return persona;
    return [NSString stringWithFormat:@"%@\n\n%@\n",
            persona, [notes componentsJoinedByString:@"\n\n"]];
}

static NSError * apToolError(NSString * text) {
    return [NSError errorWithDomain:@"com.elarity.Apertura" code:1
                           userInfo:@{ NSLocalizedDescriptionKey : text }];
}

- (void)handleLocalTime:(NSDictionary<NSString *, id> *)args
             completion:(void (^)(APContent *, NSError *))completion {
    NSDateFormatter * fmt = [[NSDateFormatter alloc] init];
    fmt.dateStyle = NSDateFormatterFullStyle;
    fmt.timeStyle = NSDateFormatterMediumStyle;
    completion([APContent textContent:[fmt stringFromDate:NSDate.date]], nil);
}

// Tool handlers run on the ENGINE thread; the persona rows live on the main-queue
// view context. Hop to main for the Core Data work — the engine thread waits on the
// tool completion, the main thread is free mid-generation, so there is no deadlock.

- (void)handleRecordLegend:(NSDictionary<NSString *, id> *)args
                completion:(void (^)(APContent *, NSError *))completion {
    NSString * rawTitle = [args[@"title"] isKindOfClass:NSString.class] ? args[@"title"] : nil;
    NSString * entry = [args[@"entry"] isKindOfClass:NSString.class] ? args[@"entry"] : nil;
    if (!rawTitle.length || !entry.length) {
        completion(nil, apToolError(@"record_legend needs both title and entry")); return;
    }
    dispatch_async(dispatch_get_main_queue(), ^{
        // Titles often arrive already prefixed ("Legend: X") — the heading adds its own.
        NSString * title = rawTitle;
        NSRange pfx = [title rangeOfString:@"^\\s*(##\\s*)?Legend:\\s*"
                                   options:NSRegularExpressionSearch | NSCaseInsensitiveSearch];
        if (pfx.location == 0 && pfx.length < title.length)
            title = [title substringFromIndex:NSMaxRange(pfx)];
        CDPersona * persona = self.activePersona;
        if (!persona.body.length) {
            completion(nil, apToolError(@"persona scripture unreadable")); return;
        }
        [persona snapshotBeforeEditWithNote:title author:@"record_legend"];
        [persona updateBody:[persona.body
            stringByAppendingFormat:@"\n\n## Legend: %@\n\n%@\n", title, entry]];
        NSError * error = nil;
        if (![persona.managedObjectContext save:&error]) {
            completion(nil, apToolError(error.localizedDescription ?: @"save failed")); return;
        }
        completion([APContent textContent:[NSString stringWithFormat:
            @"Inscribed '%@' in the Hall of Legends (%lu characters). The prior scripture is archived. You will carry it from your next waking.",
            title, (unsigned long) entry.length]], nil);
    });
}

- (void)handleRevisePersona:(NSDictionary<NSString *, id> *)args
                 completion:(void (^)(APContent *, NSError *))completion {
    NSString * find    = [args[@"find"] isKindOfClass:NSString.class] ? args[@"find"] : nil;
    NSString * replace = [args[@"replace"] isKindOfClass:NSString.class] ? args[@"replace"] : @"";
    if (!find.length) {
        completion(nil, apToolError(@"revise_persona needs find (the exact current text)")); return;
    }
    dispatch_async(dispatch_get_main_queue(), ^{
        CDPersona * persona = self.activePersona;
        NSString * doc = persona.body;
        if (!doc.length) { completion(nil, apToolError(@"persona scripture unreadable")); return; }
        NSUInteger matches = [doc componentsSeparatedByString:find].count - 1;
        if (matches == 0) {
            completion(nil, apToolError(
                @"found nowhere in the scripture — quote the passage exactly, including whitespace and line breaks")); return;
        }
        if (matches > 1) {
            completion(nil, apToolError([NSString stringWithFormat:
                @"matches %lu places — include more surrounding context so it is unique",
                (unsigned long) matches])); return;
        }
        [persona snapshotBeforeEditWithNote:[NSString stringWithFormat:@"\"%@…\"",
                [find substringToIndex:MIN(find.length, (NSUInteger) 60)]]
                                     author:@"revise_persona"];
        [persona updateBody:[doc stringByReplacingOccurrencesOfString:find withString:replace]];
        NSError * error = nil;
        if (![persona.managedObjectContext save:&error]) {
            completion(nil, apToolError(error.localizedDescription ?: @"save failed")); return;
        }
        completion([APContent textContent:[NSString stringWithFormat:
            @"Revised (%ld characters -> %ld). The prior scripture is archived. You will carry the change from your next waking.",
            (long) find.length, (long) replace.length]], nil);
    });
}

#pragma mark - APSessionDelegate

- (void)sessionContextIsNearlyFull:(APSession *)session {
    [self setBusy:NO status:@"Context is nearly full — consider restarting the conversation."];
}

// Tool activity renders from the tool-call DELTA (appendDelta:), in stream order — but
// that delta arrives when the call is OVER, and a research call runs for minutes with
// nothing streaming. The status line says so while it runs. (shouldInvokeTool arrives on
// the engine thread, just before the tool is invoked; didInvokeTool on the main queue.)
- (BOOL)session:(APSession *)session shouldInvokeTool:(id<APTool>)tool
      arguments:(NSDictionary<NSString *, id> *)arguments {
    if ([tool.name isEqualToString:APAnthropicResearchToolName]) {
        BOOL thorough = [arguments[@"depth"] isEqual:@"thorough"];
        dispatch_async(dispatch_get_main_queue(), ^{
            if (self.currentTask)
                [self setBusy:YES status:thorough
                    ? [NSString stringWithFormat:@"👁️ %@ is looking outward — Claude is researching (thorough: this can take a few minutes)…", [self personaName]]
                    : [NSString stringWithFormat:@"👁️ %@ is looking outward — Claude is researching…", [self personaName]]];
        });
    }
    return YES;
}

- (void)session:(APSession *)session didInvokeTool:(NSString *)toolName
      arguments:(NSDictionary<NSString *, id> *)arguments result:(NSString *)result {
    if ([toolName isEqualToString:APAnthropicResearchToolName] && self.currentTask)
        [self setBusy:YES status:[NSString stringWithFormat:@"%@ is thinking…", [self personaName]]];
}

@end
