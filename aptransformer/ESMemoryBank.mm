#include "ESMemoryBank.h"
#include "ESGemma4TextForCausalLM.h"
#include "ESKVCache.h"
#include "ESModelConfig.h"

#import <Foundation/Foundation.h>
#include <algorithm>
#include <stdexcept>

namespace es {

void ESMemoryBank::addStone(ESMemoryStone stone) {
    if (stone.id.empty())
        throw std::invalid_argument("ESMemoryBank::addStone: stone id must not be empty");
    for (auto & existing : stones_) {
        if (existing.id == stone.id) {
            existing = std::move(stone);
            markDirty();
            return;
        }
    }
    stones_.push_back(std::move(stone));
    markDirty();
}

bool ESMemoryBank::removeStone(const std::string & id) {
    for (auto it = stones_.begin(); it != stones_.end(); ++it) {
        if (it->id == id) {
            stones_.erase(it);
            summoned_.erase(id);
            markDirty();
            return true;
        }
    }
    return false;
}

ESMemoryStone * ESMemoryBank::findStone(const std::string & id) {
    for (auto & s : stones_) if (s.id == id) return &s;
    return nullptr;
}

const ESMemoryStone * ESMemoryBank::findStone(const std::string & id) const {
    for (const auto & s : stones_) if (s.id == id) return &s;
    return nullptr;
}

bool ESMemoryBank::setPinned(const std::string & id, bool pinned) {
    ESMemoryStone * s = findStone(id);
    if (!s) return false;
    if (s->pinned != pinned) { s->pinned = pinned; markDirty(); }
    return true;
}

bool ESMemoryBank::setBeta(const std::string & id, float beta) {
    ESMemoryStone * s = findStone(id);
    if (!s) return false;
    if (s->beta != beta) { s->beta = beta; markDirty(); }
    return true;
}

bool ESMemoryBank::summon(const std::string & id) {
    if (!findStone(id)) return false;
    if (summoned_.insert(id).second) markDirty();
    return true;
}

void ESMemoryBank::unsummon(const std::string & id) {
    if (summoned_.erase(id) > 0) markDirty();
}

void ESMemoryBank::clearSummoned() {
    if (!summoned_.empty()) { summoned_.clear(); markDirty(); }
}

void ESMemoryBank::setRoPEMode(ESMemoryRoPEMode mode, int virtualBase) {
    if (ropeMode_ != mode || virtualBase_ != virtualBase) {
        ropeMode_ = mode;
        virtualBase_ = virtualBase;
        markDirty();
    }
}

void ESMemoryBank::rebuildActiveIfNeeded() const {
    if (!dirty_) return;
    dirty_ = false;
    activeIds_.clear();
    activeTitles_.clear();
    activeBetas_.clear();
    activeByLayer_.clear();
    activeTokens_ = 0;

    std::vector<const ESMemoryStone *> active;
    for (const auto & s : stones_) {
        if ((s.pinned || summoned_.count(s.id) > 0) && s.numTokens > 0 && !s.kRawByLayer.empty()) {
            active.push_back(&s);
        }
    }
    if (active.empty()) return;
    if ((int) active.size() > kMaxActiveStones)
        throw std::runtime_error("ESMemoryBank: active stone count exceeds kMaxActiveStones (64)");

    // Build shared per-row metadata arrays (rowPos, rowBeta, rowStone).
    int totalRows = 0;
    for (const auto * s : active) totalRows += s->numTokens;
    std::vector<int32_t> posVec;   posVec.reserve(totalRows);
    std::vector<float>   betaVec;  betaVec.reserve(totalRows);
    std::vector<int32_t> stoneVec; stoneVec.reserve(totalRows);

    int cursor = 0;
    for (int si = 0; si < (int) active.size(); ++si) {
        const ESMemoryStone * s = active[si];
        activeIds_.push_back(s->id);
        activeTitles_.push_back(s->title);
        activeBetas_.push_back(s->beta);
        for (int r = 0; r < s->numTokens; ++r) {
            int32_t p = -1;
            if (ropeMode_ == ESMemoryRoPEMode::virtualPast)      p = virtualBase_ + cursor + r;
            else if (ropeMode_ == ESMemoryRoPEMode::originalPos) p = s->encodedOffset + r;
            posVec.push_back(p);
            betaVec.push_back(s->beta);
            stoneVec.push_back(si);
        }
        cursor += s->numTokens;
    }
    activeTokens_ = totalRows;

    mx::array rowPos(posVec.data(),     {totalRows}, mx::int32);
    mx::array rowBeta(betaVec.data(),   {totalRows}, mx::float32);
    mx::array rowStone(stoneVec.data(), {totalRows}, mx::int32);
    mx::eval(rowPos, rowBeta, rowStone);

    // Collect the global layer indices present in the first active stone.
    std::vector<int> layers;
    for (const auto & kv : active[0]->kRawByLayer) layers.push_back(kv.first);
    std::sort(layers.begin(), layers.end());

    for (int layerIdx : layers) {
        std::vector<mx::array> parts;
        parts.reserve(active.size());
        for (const auto * s : active) {
            auto it = s->kRawByLayer.find(layerIdx);
            if (it == s->kRawByLayer.end())
                throw std::runtime_error("ESMemoryBank: stone '" + s->id +
                                         "' missing global layer " + std::to_string(layerIdx));
            parts.push_back(it->second);
        }
        mx::array cat = (parts.size() == 1)
            ? mx::contiguous(parts[0])
            : mx::contiguous(mx::concatenate(parts, /*axis=*/1));
        mx::eval(cat);

        ESMemoryActiveLayer al;
        al.kRaw      = std::move(cat);
        al.rowPos    = rowPos;
        al.rowBeta   = rowBeta;
        al.rowStone  = rowStone;
        al.totalRows = totalRows;
        al.numStones = (int) active.size();
        activeByLayer_.emplace(layerIdx, std::move(al));
    }
}

bool ESMemoryBank::hasActiveMemory() const {
    for (const auto & s : stones_) {
        if ((s.pinned || summoned_.count(s.id) > 0) && s.numTokens > 0 && !s.kRawByLayer.empty())
            return true;
    }
    return false;
}

int ESMemoryBank::activeTokenCount() const {
    int total = 0;
    for (const auto & s : stones_) {
        if ((s.pinned || summoned_.count(s.id) > 0) && s.numTokens > 0 && !s.kRawByLayer.empty())
            total += s.numTokens;
    }
    return total;
}

int ESMemoryBank::activeStoneCount() const {
    int count = 0;
    for (const auto & s : stones_) {
        if ((s.pinned || summoned_.count(s.id) > 0) && s.numTokens > 0 && !s.kRawByLayer.empty())
            ++count;
    }
    return count;
}

const std::vector<std::string> & ESMemoryBank::activeStoneIds() const {
    // Rebuild CPU-only metadata lists without touching MLX arrays (safe from any thread).
    activeIds_.clear();
    activeTitles_.clear();
    activeBetas_.clear();
    for (const auto & s : stones_) {
        if ((s.pinned || summoned_.count(s.id) > 0) && s.numTokens > 0 && !s.kRawByLayer.empty()) {
            activeIds_.push_back(s.id);
            activeTitles_.push_back(s.title);
            activeBetas_.push_back(s.beta);
        }
    }
    return activeIds_;
}

const ESMemoryActiveLayer * ESMemoryBank::activeLayer(int layerIdx) const {
    rebuildActiveIfNeeded();
    auto it = activeByLayer_.find(layerIdx);
    return (it == activeByLayer_.end()) ? nullptr : &it->second;
}

ESMemoryStone ESMemoryBank::encodeStone(const ESGemma4TextForCausalLM & lm,
                                        ESKVCache & cache,
                                        int basePos,
                                        const std::vector<int> & stoneTokens,
                                        const std::string & id,
                                        const std::string & title,
                                        bool pinned,
                                        float beta) {
    const ESModelConfig & cfg = lm.config();
    if (!cfg.rawKV)
        throw std::runtime_error("ESMemoryBank::encodeStone: requires config.rawKV = true");
    if (stoneTokens.empty())
        throw std::invalid_argument("ESMemoryBank::encodeStone: stoneTokens must not be empty");
    if (basePos <= 0)
        throw std::invalid_argument("ESMemoryBank::encodeStone: cache must be primed (basePos > 0)");

    // Detach any attached memory bank while encoding so the stone encodes cleanly in the
    // persona frame without circularly attending to itself or other stones.
    ESMemoryBank * prevBank = cache.memoryBank();
    cache.setMemoryBank(nullptr);

    struct Guard {
        ESKVCache & c;
        ESMemoryBank * prev;
        ~Guard() { c.setMemoryBank(prev); }
    } guard{cache, prevBank};

    if (!cache.markRewindPoint(basePos))
        throw std::runtime_error("ESMemoryBank::encodeStone: cache cannot mark rewind point at basePos");

    mx::array ll = lm.lastLogits(stoneTokens, &cache, basePos);
    mx::eval(ll);

    const int n = (int) stoneTokens.size();
    ESMemoryStone stone;
    stone.id            = id;
    stone.title         = title;
    stone.pinned        = pinned;
    stone.beta          = beta;
    stone.numTokens     = n;
    stone.encodedOffset = basePos;

    for (int i = 0; i < cfg.numHiddenLayers; ++i) {
        if (cfg.isSliding(i)) continue;
        mx::array slice = cache.extractRawSlice(i, basePos, basePos + n);
        mx::eval(slice);
        stone.kRawByLayer.emplace(i, std::move(slice));
    }

    int rewound = cache.rewindToMark();
    if (rewound != basePos)
        throw std::runtime_error("ESMemoryBank::encodeStone: cache rewindToMark failed after encoding");

    return stone;
}

bool ESMemoryBank::save(const std::string & path, std::string * error) const {
    auto fail = [&](const std::string & msg) { if (error) *error = msg; return false; };
    @autoreleasepool {
        std::unordered_map<std::string, mx::array> tensors;
        NSMutableArray * stonesJson = [NSMutableArray arrayWithCapacity:stones_.size()];

        for (size_t si = 0; si < stones_.size(); ++si) {
            const ESMemoryStone & s = stones_[si];
            NSMutableArray * layerNums = [NSMutableArray arrayWithCapacity:s.kRawByLayer.size()];
            std::vector<int> layerIdx;
            for (const auto & kv : s.kRawByLayer) layerIdx.push_back(kv.first);
            std::sort(layerIdx.begin(), layerIdx.end());
            for (int l : layerIdx) {
                [layerNums addObject:@(l)];
                std::string key = "s" + std::to_string(si) + "_l" + std::to_string(l);
                tensors.emplace(std::move(key), s.kRawByLayer.at(l));
            }
            [stonesJson addObject:@{
                @"id"             : [NSString stringWithUTF8String:s.id.c_str()],
                @"title"          : [NSString stringWithUTF8String:s.title.c_str()],
                @"pinned"         : @(s.pinned),
                @"beta"           : @(s.beta),
                @"num_tokens"     : @(s.numTokens),
                @"encoded_offset" : @(s.encodedOffset),
                @"layers"         : layerNums,
            }];
        }

        NSDictionary * manifest = @{
            @"format_version" : @1,
            @"kind"           : @"apertura-memory-bank",
            @"stones"         : stonesJson,
        };
        NSError * jerr = nil;
        NSData * jdata = [NSJSONSerialization dataWithJSONObject:manifest options:0 error:&jerr];
        if (!jdata) return fail("ESMemoryBank::save: manifest JSON serialization failed");
        std::string manifestStr((const char *) jdata.bytes, jdata.length);

        std::unordered_map<std::string, std::string> meta = {
            {"apertura.memory_manifest", std::move(manifestStr)},
        };

        // Atomic write via sibling temp file (same volume -> atomic rename).
        // Keep the .safetensors suffix because mx::save_safetensors appends it otherwise.
        NSString * dstPath = [NSString stringWithUTF8String:path.c_str()];
        NSString * dirPath = [dstPath stringByDeletingLastPathComponent];
        NSFileManager * fm = [NSFileManager defaultManager];
        if (dirPath.length > 0)
            [fm createDirectoryAtPath:dirPath withIntermediateDirectories:YES attributes:nil error:nil];
        NSString * tmpName = [NSString stringWithFormat:@".tmp-%@-%@",
                              [[NSUUID UUID] UUIDString], dstPath.lastPathComponent];
        NSString * tmpPath = dirPath.length > 0
            ? [dirPath stringByAppendingPathComponent:tmpName]
            : tmpName;
        try {
            mx::save_safetensors(std::string(tmpPath.UTF8String), tensors, meta);
        } catch (const std::exception & e) {
            [fm removeItemAtPath:tmpPath error:nil];
            return fail(std::string("ESMemoryBank::save: ") + e.what());
        }
        NSError * ferr = nil;
        NSURL * tmpURL = [NSURL fileURLWithPath:tmpPath];
        NSURL * dstURL = [NSURL fileURLWithPath:dstPath];
        BOOL ok = NO;
        if ([fm fileExistsAtPath:dstPath]) {
            ok = [fm replaceItemAtURL:dstURL withItemAtURL:tmpURL backupItemName:nil
                              options:0 resultingItemURL:nil error:&ferr];
        } else {
            ok = [fm moveItemAtURL:tmpURL toURL:dstURL error:&ferr];
        }
        if (!ok) {
            [fm removeItemAtPath:tmpPath error:nil];
            return fail(std::string("ESMemoryBank::save: rename failed: ") +
                        (ferr ? ferr.localizedDescription.UTF8String : "unknown"));
        }
        return true;
    }
}

ESMemoryBank ESMemoryBank::load(const std::string & path) {
    auto loaded = mx::load_safetensors(path);
    const auto & tensors = loaded.first;
    const auto & meta    = loaded.second;
    auto it = meta.find("apertura.memory_manifest");
    if (it == meta.end())
        throw std::runtime_error("ESMemoryBank::load: missing apertura.memory_manifest in " + path);

    ESMemoryBank bank;
    @autoreleasepool {
        NSData * data = [NSData dataWithBytes:it->second.data() length:it->second.size()];
        NSError * jerr = nil;
        NSDictionary * manifest = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
        if (![manifest isKindOfClass:NSDictionary.class] ||
            ![manifest[@"kind"] isEqual:@"apertura-memory-bank"])
            throw std::runtime_error("ESMemoryBank::load: invalid manifest in " + path);

        NSArray * stonesJson = manifest[@"stones"];
        if (![stonesJson isKindOfClass:NSArray.class])
            throw std::runtime_error("ESMemoryBank::load: missing stones array in " + path);

        std::vector<mx::array> toEval;
        for (NSUInteger si = 0; si < stonesJson.count; ++si) {
            NSDictionary * sd = stonesJson[si];
            ESMemoryStone s;
            s.id            = [sd[@"id"] UTF8String] ?: "";
            s.title         = [sd[@"title"] UTF8String] ?: "";
            s.pinned        = [sd[@"pinned"] boolValue];
            s.beta          = [sd[@"beta"] floatValue];
            s.numTokens     = [sd[@"num_tokens"] intValue];
            s.encodedOffset = [sd[@"encoded_offset"] intValue];
            for (NSNumber * lnum in sd[@"layers"]) {
                int l = lnum.intValue;
                std::string key = "s" + std::to_string(si) + "_l" + std::to_string(l);
                auto tit = tensors.find(key);
                if (tit == tensors.end())
                    throw std::runtime_error("ESMemoryBank::load: missing tensor " + key);
                toEval.push_back(tit->second);
                s.kRawByLayer.emplace(l, tit->second);
            }
            bank.addStone(std::move(s));
        }
        // Materialize loaded buffers now so no lazy Load primitive stays bound to the caller's CPU stream.
        if (!toEval.empty()) mx::eval(toEval);
    }
    return bank;
}

void ESMemoryBank::resetTelemetry() {
    pendingTelemetry_.clear();
    telemetry_.clear();
}

void ESMemoryBank::recordLayerMass(int layerIdx, const std::vector<float> & headMeanStoneMass,
                                   float headMeanLiveMass) {
    if (!telemetryEnabled_) return;
    auto & entry = telemetry_[layerIdx];
    if (entry.layerIdx < 0) {
        entry.layerIdx = layerIdx;
        entry.stoneMassSum.assign(headMeanStoneMass.size(), 0.0f);
    } else if (entry.stoneMassSum.size() != headMeanStoneMass.size()) {
        // Active stone set changed mid-run; reset this layer's accumulator to match.
        entry.stoneMassSum.assign(headMeanStoneMass.size(), 0.0f);
        entry.liveMassSum = 0.0f;
        entry.steps = 0;
    }
    for (size_t i = 0; i < headMeanStoneMass.size(); ++i)
        entry.stoneMassSum[i] += headMeanStoneMass[i];
    entry.liveMassSum += headMeanLiveMass;
    entry.steps += 1;
}

void ESMemoryBank::recordLayerMassLazy(int layerIdx, const mx::array & headMeanStoneMass,
                                       const mx::array & headMeanLiveMass) {
    if (!telemetryEnabled_) return;
    pendingTelemetry_.push_back({layerIdx, headMeanStoneMass, headMeanLiveMass});
    // Periodically drain if a long run accumulates many steps so pending tensors stay tiny.
    if (pendingTelemetry_.size() >= 640) flushTelemetry();
}

void ESMemoryBank::flushTelemetry() const {
    if (pendingTelemetry_.empty()) return;
    std::vector<mx::array> arrs;
    arrs.reserve(pendingTelemetry_.size() * 2);
    for (const auto & p : pendingTelemetry_) {
        arrs.push_back(p.stoneMass);
        arrs.push_back(p.liveMass);
    }
    mx::eval(arrs);
    for (const auto & p : pendingTelemetry_) {
        const int n = p.stoneMass.shape(0);
        const float * sp = p.stoneMass.data<float>();
        const float lm = p.liveMass.item<float>();
        auto & entry = telemetry_[p.layerIdx];
        if (entry.layerIdx < 0) {
            entry.layerIdx = p.layerIdx;
            entry.stoneMassSum.assign(n, 0.0f);
        } else if ((int) entry.stoneMassSum.size() != n) {
            entry.stoneMassSum.assign(n, 0.0f);
            entry.liveMassSum = 0.0f;
            entry.steps = 0;
        }
        for (int i = 0; i < n; ++i) entry.stoneMassSum[i] += sp[i];
        entry.liveMassSum += lm;
        entry.steps += 1;
    }
    pendingTelemetry_.clear();
}

ESMemoryTelemetry ESMemoryBank::telemetrySnapshot() const {
    // Refresh CPU metadata lists without touching MLX tensors; flush pending telemetry if any.
    (void) activeStoneIds();
    flushTelemetry();
    ESMemoryTelemetry out;
    out.stoneIds    = activeIds_;
    out.stoneTitles = activeTitles_;
    out.stoneBetas  = activeBetas_;
    std::vector<int> layers;
    for (const auto & kv : telemetry_) layers.push_back(kv.first);
    std::sort(layers.begin(), layers.end());
    for (int l : layers) out.byLayer.push_back(telemetry_.at(l));
    return out;
}

}  // namespace es
