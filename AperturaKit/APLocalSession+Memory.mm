//  APLocalSession+Memory — Palimpsest Memory Bank attachment and persona-frame encoding.
#import "APLocalSession+Checkpointing.h"
#import "APMemoryBankInternal.h"
#import "APError.h"

#include "ESMemoryBank.h"
#include <string>
#include <vector>

@implementation APLocalSession (PalimpsestMemory)

- (BOOL)supportsMemoryBank {
    return [_model internalConfig]->rawKV;
}

- (nullable APMemoryBank *)memoryBank {
    @synchronized(self) { return _memoryBank; }
}

- (void)setMemoryBank:(nullable APMemoryBank *)memoryBank {
    if (memoryBank && !self.supportsMemoryBank) {
        // Guard cleanly: do not attach a bank to a non-rawKV session.
        @throw [NSException exceptionWithName:NSInvalidArgumentException
                                       reason:@"APLocalSession.memoryBank requires APGlobalKVCacheModeRaw or APGlobalKVCacheModeRawQ8"
                                     userInfo:nil];
    }
    [_model performOnEngineAndWait:^{
        @synchronized(self) { self->_memoryBank = memoryBank; }
        self->_cache->setMemoryBank(memoryBank ? [memoryBank internalMemoryBank] : nullptr);
    }];
}

- (void)encodeMemoryStoneWithID:(NSString *)stoneID
                          title:(NSString *)title
                           text:(NSString *)text
                         pinned:(BOOL)pinned
                           beta:(float)beta
                       intoBank:(APMemoryBank *)bank
                     completion:(void (^)(APMemoryStoneInfo *_Nullable, NSError *_Nullable))completion {
    NSString * sid = [stoneID copy];
    NSString * ttl = [title copy];
    NSString * body = [text copy];
    [_model performOnEngine:^{
        if (!self.supportsMemoryBank) {
            [self deliver:^{ completion(nil, APMakeError(APErrorInvalidMessage,
                @"encoding a memory stone requires APGlobalKVCacheModeRaw or APGlobalKVCacheModeRawQ8")); }];
            return;
        }
        int basePos = 0;
        @synchronized(self) { basePos = self->_pos; }
        if (basePos <= 0) {
            [self deliver:^{ completion(nil, APMakeError(APErrorInvalidMessage,
                @"session must be primed before encoding memory stones")); }];
            return;
        }
        if (sid.length == 0 || body.length == 0) {
            [self deliver:^{ completion(nil, APMakeError(APErrorInvalidMessage,
                @"stone identifier and text must not be empty")); }];
            return;
        }
        try {
            es::ESTokenizer * tok = [self->_model internalTokenizer];
            std::string titleStr = std::string((ttl ?: sid).UTF8String);
            std::string bodyStr  = std::string(body.UTF8String);
            size_t titlePos = titleStr.empty() ? std::string::npos : bodyStr.find(titleStr);
            bool bodyStartsWithTitle = (titlePos != std::string::npos && titlePos < 6);
            std::string formatted = bodyStartsWithTitle
                ? ("\n\nI recall from my memory:\n" + bodyStr + "\n")
                : ("\n\nI recall from my memory — " + titleStr + ":\n" + bodyStr + "\n");
            std::vector<int> ids = tok->encode(formatted, /*addSpecial=*/false);
            es::ESMemoryStone stone = es::ESMemoryBank::encodeStone(
                *[self->_model internalLM], *self->_cache, basePos, ids,
                std::string(sid.UTF8String), std::string((ttl ?: sid).UTF8String),
                pinned, beta);
            APMemoryStoneInfo * info = [[APMemoryStoneInfo alloc] initWithStone:stone];
            @synchronized(bank) {
                [bank internalMemoryBank]->addStone(std::move(stone));
            }
            [self deliver:^{ completion(info, nil); }];
        } catch (const std::exception & e) {
            NSError * err = APMakeError(APErrorEngineFailure, @(e.what()));
            [self deliver:^{ completion(nil, err); }];
        }
    }];
}

- (nullable APMemoryStoneInfo *)encodeMemoryStoneWithID:(NSString *)stoneID
                                                  title:(NSString *)title
                                                   text:(NSString *)text
                                                 pinned:(BOOL)pinned
                                                   beta:(float)beta
                                               intoBank:(APMemoryBank *)bank
                                                  error:(NSError **)error {
    __block APMemoryStoneInfo * result = nil;
    __block NSError * err = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [self encodeMemoryStoneWithID:stoneID title:title text:text pinned:pinned beta:beta
                         intoBank:bank completion:^(APMemoryStoneInfo * info, NSError * e) {
        result = info;
        err = e;
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    if (!result && error) *error = err;
    return result;
}

- (BOOL)saveMemoryBankToURL:(NSURL *)url error:(NSError **)error {
    APMemoryBank * bank = self.memoryBank;
    if (!bank) {
        if (error) *error = APMakeError(APErrorInvalidMessage, @"no memory bank attached to session");
        return NO;
    }
    __block BOOL ok = NO;
    __block NSError * err = nil;
    [_model performOnEngineAndWait:^{
        ok = [bank saveToURL:url error:&err];
    }];
    if (!ok && error) *error = err;
    return ok;
}

- (nullable APGlyphCallSyntax *)palimpsestKeySyntax {
    if (!self.supportsMemoryBank) return nil;
    __weak typeof(self) weakSelf = self;
    return [APMemoryBank keySyntaxWithBankProvider:^APMemoryBank *_Nullable {
        return weakSelf.memoryBank;
    }];
}

@end
