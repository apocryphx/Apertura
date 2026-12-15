//  APMemoryBankInternal — PROJECT header (never public), Objective-C++ only.
#pragma once
#import "APMemoryBank.h"

#ifndef __cplusplus
#error "APMemoryBankInternal.h is Objective-C++ only: include it from .mm files"
#endif
#include "ESMemoryBank.h"

NS_ASSUME_NONNULL_BEGIN

@interface APMemoryStoneInfo (Internal)
- (instancetype)initWithStone:(const es::ESMemoryStone &)stone;
@end

@interface APMemoryBank (Internal)
- (es::ESMemoryBank *)internalMemoryBank;
@end

NS_ASSUME_NONNULL_END
