#include "ESWeightLoader.h"
#include <map>
#include <algorithm>
#include <cstdint>
#include <cstdio>

#import <Foundation/Foundation.h>
#import <CommonCrypto/CommonDigest.h>
#include <set>
#include <stdexcept>
#include <vector>

namespace es {

static const std::string kTextPrefix   = "model.language_model.";
static const std::string kModelPrefix  = "model.";
static const std::string kVisionPrefix = "model.vision_tower.";
static const std::string kVEmbedPrefix = "model.vision_embedder.";   // unified family
static const std::string kEmbedVPrefix = "model.embed_vision.";

// Vision tensors keep their path below `model.` (vision_tower.*, vision_embedder.*, embed_vision.*).
static bool isVisionName(const std::string & n) {
    return n.rfind(kVisionPrefix, 0) == 0 || n.rfind(kVEmbedPrefix, 0) == 0 || n.rfind(kEmbedVPrefix, 0) == 0;
}

static bool isStrippedVisionName(const std::string & n) {
    return n.rfind("vision_tower.", 0) == 0 || n.rfind("vision_embedder.", 0) == 0
        || n.rfind("embed_vision.", 0) == 0;
}

// Fast (<2 ms even for 19 GB) content-derived SHA-256 over safetensors file headers +
// optional config.json / quantization.json bytes. Rename-invariant and independent of
// non-included modalities (so adding vision.safetensors never alters text_fingerprint).
static std::string apSafetensorsHeaderFingerprint(const std::vector<std::string> & safetensorsPaths,
                                                  NSData * configData,
                                                  NSData * quantData) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char * tag = "apertura-apml-fp-v1\n";
    CC_SHA256_Update(&ctx, tag, (CC_LONG) std::strlen(tag));
    if (configData.length > 0) {
        CC_SHA256_Update(&ctx, configData.bytes, (CC_LONG) configData.length);
    }
    if (quantData.length > 0) {
        CC_SHA256_Update(&ctx, quantData.bytes, (CC_LONG) quantData.length);
    }
    for (const std::string & p : safetensorsPaths) {
        FILE * fp = std::fopen(p.c_str(), "rb");
        if (!fp) continue;
        uint64_t hlen = 0;
        if (std::fread(&hlen, 1, 8, fp) == 8 && hlen > 0 && hlen <= (64ULL * 1024ULL * 1024ULL)) {
            CC_SHA256_Update(&ctx, &hlen, 8);
            std::vector<uint8_t> hdr((size_t) hlen);
            if (std::fread(hdr.data(), 1, (size_t) hlen, fp) == (size_t) hlen) {
                CC_SHA256_Update(&ctx, hdr.data(), (CC_LONG) hlen);
            }
        }
        std::fclose(fp);
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i)
        std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    return std::string(hex);
}

static bool apLayerIndexOf(const std::string & name, int & outLayer) {
    if (name.rfind("layers.", 0) != 0) return false;
    size_t dot = name.find('.', 7);
    if (dot == std::string::npos || dot == 7) return false;
    try {
        outLayer = std::stoi(name.substr(7, dot - 7));
        return true;
    } catch (...) {
        return false;
    }
}

static bool apIsGlobalAttnProj(const std::string & name, const ESModelConfig & cfg) {
    int layer = -1;
    if (!apLayerIndexOf(name, layer) || layer < 0 || layer >= cfg.numHiddenLayers) return false;
    if (cfg.isSliding(layer)) return false;
    return name.find(".self_attn.") != std::string::npos &&
           (name.size() >= 7 && name.compare(name.size() - 7, 7, ".weight") == 0) &&
           (name.find("q_proj.weight") != std::string::npos ||
            name.find("k_proj.weight") != std::string::npos ||
            name.find("v_proj.weight") != std::string::npos ||
            name.find("o_proj.weight") != std::string::npos);
}

ESWeightLoader::ESWeightLoader(const std::string & modelDir, const ESModelConfig & config) {
    @autoreleasepool {
        NSString * mdir = [NSString stringWithUTF8String:modelDir.c_str()];
        NSData * mdata = [NSData dataWithContentsOfFile:[mdir stringByAppendingPathComponent:@"manifest.json"]];
        if (mdata) {
            NSDictionary * m = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:nil];
            if ([[m objectForKey:@"kind"] isEqual:@"apertura-model"]) { loadBundle(modelDir, config); return; }
        }
    }
    loadHF(modelDir, config);
}

void ESWeightLoader::loadHF(const std::string & modelDir, const ESModelConfig & config) {
    @autoreleasepool {
        NSString * dir = [NSString stringWithUTF8String:modelDir.c_str()];
        NSString * indexPath = [dir stringByAppendingPathComponent:@"model.safetensors.index.json"];
        NSData * idxData = [NSData dataWithContentsOfFile:indexPath];

        // Collect the set of shard files we need (those holding text-decoder weights).
        std::set<std::string> shards;
        if (idxData) {
            NSDictionary * idx = [NSJSONSerialization JSONObjectWithData:idxData options:0 error:nil];
            NSDictionary * wmap = idx[@"weight_map"];
            for (NSString * wname in wmap) {
                std::string n = [wname UTF8String];
                if (n.rfind(kTextPrefix, 0) == 0 || (config.hasVision() && isVisionName(n))) {
                    shards.insert([wmap[wname] UTF8String]);
                }
            }
        } else {
            // Single-file fallback.
            shards.insert("model.safetensors");
        }

        for (const std::string & shard : shards) {
            NSString * shardPath = [dir stringByAppendingPathComponent:@(shard.c_str())];
            auto loaded = mx::load_safetensors([shardPath UTF8String]);
            for (auto & kv : loaded.first) {
                const std::string & name = kv.first;
                std::string key;
                if (name.rfind(kTextPrefix, 0) == 0) key = name.substr(kTextPrefix.size());
                else if (config.hasVision() && isVisionName(name)) key = name.substr(kModelPrefix.size());
                else continue;  // audio tower (and vision on a text-only load)
                weights_.emplace(std::move(key), mx::astype(kv.second, config.computeDtype));
            }
        }

        if (weights_.find("embed_tokens.weight") == weights_.end()) {
            throw std::runtime_error("ESWeightLoader: embed_tokens.weight not found under " +
                                     kTextPrefix + " in " + modelDir);
        }
    }
}

const mx::array & ESWeightLoader::get(const std::string & name) const {
    auto it = weights_.find(name);
    if (it == weights_.end()) {
        throw std::runtime_error("ESWeightLoader: missing tensor '" + name + "'");
    }
    return it->second;
}

const mx::array & ESWeightLoader::layer(int idx, const std::string & suffix) const {
    return get("layers." + std::to_string(idx) + "." + suffix);
}

#pragma mark - Bundle (.apml) reload

void ESWeightLoader::loadBundle(const std::string & packageDir, const ESModelConfig & config) {
    (void) config;  // bundle tensors are stored verbatim — no compute-dtype cast
    @autoreleasepool {
        isBundle_ = true;
        NSString * dir = [NSString stringWithUTF8String:packageDir.c_str()];
        NSData * md = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"manifest.json"]];
        NSDictionary * manifest = md ? [NSJSONSerialization JSONObjectWithData:md options:0 error:nil] : nil;
        if (![manifest isKindOfClass:NSDictionary.class])
            throw std::runtime_error("ESWeightLoader: missing/invalid manifest.json in bundle " + packageDir);

        // Contract validation (BUNDLE.md §4): refuse unknown format_version, architecture,
        // runtime, or quantization scheme rather than failing deep inside layer construction.
        NSNumber * fmtVer = [manifest[@"format_version"] isKindOfClass:NSNumber.class]
            ? manifest[@"format_version"] : nil;
        if (!fmtVer || fmtVer.intValue != 1) {
            throw std::runtime_error("ESWeightLoader: unsupported .apml format_version " +
                (fmtVer ? std::to_string(fmtVer.intValue) : std::string("(missing)")) +
                " in bundle " + packageDir);
        }
        NSString * arch = [manifest[@"architecture"] isKindOfClass:NSString.class]
            ? manifest[@"architecture"] : nil;
        if (arch.length && !([arch isEqualToString:@"gemma4"] || [arch isEqualToString:@"gemma4_text"])) {
            throw std::runtime_error("ESWeightLoader: unsupported .apml architecture '" +
                std::string(arch.UTF8String) + "' in bundle " + packageDir);
        }

        NSString * defId = [manifest[@"default_variant"] isKindOfClass:NSString.class]
            ? manifest[@"default_variant"] : nil;
        NSDictionary * variant = nil;
        NSArray * variants = [manifest[@"variants"] isKindOfClass:NSArray.class] ? manifest[@"variants"] : nil;
        for (id entry in variants) {
            if ([entry isKindOfClass:NSDictionary.class] && [entry[@"id"] isEqual:defId]) {
                variant = entry;
                break;
            }
        }
        if (!variant) throw std::runtime_error("ESWeightLoader: default_variant not found in manifest");

        NSString * runtime = [variant[@"runtime"] isKindOfClass:NSString.class] ? variant[@"runtime"] : nil;
        if (runtime.length && ![runtime isEqualToString:@"mlx"]) {
            throw std::runtime_error("ESWeightLoader: unsupported .apml variant runtime '" +
                std::string(runtime.UTF8String) + "' (expected 'mlx') in bundle " + packageDir);
        }

        NSDictionary * q = [variant[@"quantization"] isKindOfClass:NSDictionary.class]
            ? variant[@"quantization"] : nil;
        NSString * scheme = [q[@"scheme"] isKindOfClass:NSString.class] ? q[@"scheme"] : nil;
        if (scheme.length && ![scheme isEqualToString:@"mlx-affine"]) {
            throw std::runtime_error("ESWeightLoader: unsupported .apml quantization scheme '" +
                std::string(scheme.UTF8String) + "' (expected 'mlx-affine') in bundle " + packageDir);
        }
        bundleBits_      = [q[@"bits"] intValue];
        bundleGroupSize_ = [q[@"group_size"] intValue];
        bundleEmbedBits_ = [q[@"embed_bits"] intValue];
        bundlePleBits_   = [q[@"ple_bits"] intValue];   // absent in pre-ple bundles -> 0 (bf16 table)
        bundleLattice_   = q[@"lattice"] != nil;         // lattice-exact QAT recipe (2026-10-09)

        NSString * vpath = [variant[@"path"] isKindOfClass:NSString.class] ? variant[@"path"] : nil;
        NSArray * files = [variant[@"files"] isKindOfClass:NSArray.class] ? variant[@"files"] : nil;
        if (!vpath.length || !files.count)
            throw std::runtime_error("ESWeightLoader: variant missing path or files in manifest");
        if ([[vpath pathComponents] containsObject:@".."] || [vpath isAbsolutePath])
            throw std::runtime_error("ESWeightLoader: unsafe variant path '" + std::string(vpath.UTF8String) + "'");

        NSString * variantFullDir = [dir stringByAppendingPathComponent:vpath];

        // Load optional per-tensor quantization overrides from weights/<variant>/quantization.json.
        NSData * qFileData = [NSData dataWithContentsOfFile:
                              [variantFullDir stringByAppendingPathComponent:@"quantization.json"]];
        if (qFileData) {
            NSDictionary * qFile = [NSJSONSerialization JSONObjectWithData:qFileData options:0 error:nil];
            NSDictionary * pt = [qFile[@"per_tensor"] isKindOfClass:NSDictionary.class]
                ? qFile[@"per_tensor"] : nil;
            for (id kObj in pt) {
                if (![kObj isKindOfClass:NSString.class]) continue;
                NSDictionary * spec = [pt[kObj] isKindOfClass:NSDictionary.class] ? pt[kObj] : nil;
                if (!spec) continue;
                int b = spec[@"bits"] ? [spec[@"bits"] intValue] : bundleBits_;
                int g = spec[@"group_size"] ? [spec[@"group_size"] intValue] : bundleGroupSize_;
                perTensorQuant_.emplace(std::string([(NSString *)kObj UTF8String]), QuantSpec{b, g});
            }
        }

        auto loadFileList = [&](NSArray * list, std::vector<std::string> & outPaths) {
            for (id fObj in list) {
                if (![fObj isKindOfClass:NSString.class]) continue;
                NSString * f = (NSString *) fObj;
                if ([[f pathComponents] containsObject:@".."] || [f isAbsolutePath])
                    throw std::runtime_error("ESWeightLoader: unsafe variant file '" + std::string(f.UTF8String) + "'");
                NSString * stPath = [variantFullDir stringByAppendingPathComponent:f];
                std::string pStr([stPath UTF8String]);
                outPaths.push_back(pStr);
                auto loaded = mx::load_safetensors(pStr);
                for (auto & kv : loaded.first) {
                    weights_.emplace(kv.first, kv.second);  // verbatim: packed u32 stays u32
                }
            }
        };

        std::vector<std::string> textPaths, visionPaths;
        loadFileList(files, textPaths);

        // Optional separate vision_files (v1.1): loaded iff config.hasVision() is true so
        // text-only loads never map vision weights.
        NSArray * visionFiles = [variant[@"vision_files"] isKindOfClass:NSArray.class]
            ? variant[@"vision_files"] : nil;
        if (visionFiles.count && config.hasVision()) {
            loadFileList(visionFiles, visionPaths);
        }

        // Rename-invariant fingerprints: use manifest values when stamped, else compute in <2 ms.
        NSString * tfp = [variant[@"text_fingerprint"] isKindOfClass:NSString.class]
            ? variant[@"text_fingerprint"] : nil;
        NSData * cfgData = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"config.json"]];
        if (tfp.length) {
            textFingerprint_ = std::string(tfp.UTF8String);
        } else {
            textFingerprint_ = apSafetensorsHeaderFingerprint(textPaths, cfgData, qFileData);
        }
        NSString * vfp = [variant[@"vision_fingerprint"] isKindOfClass:NSString.class]
            ? variant[@"vision_fingerprint"] : nil;
        if (vfp.length) {
            visionFingerprint_ = std::string(vfp.UTF8String);
        } else if (!visionPaths.empty()) {
            visionFingerprint_ = apSafetensorsHeaderFingerprint(visionPaths, nil, nil);
        }

        if (weights_.find("embed_tokens.weight") == weights_.end())
            throw std::runtime_error("ESWeightLoader: embed_tokens.weight missing in bundle " + packageDir);
    }
}

ESWeightLoader::QuantTriple ESWeightLoader::quantized(const std::string & name) const {
    return { get(name), get(name + ".scales"), get(name + ".biases") };
}

ESWeightLoader::QuantSpec ESWeightLoader::quantSpecFor(const std::string & name, int defaultBits) const {
    auto it = perTensorQuant_.find(name);
    if (it != perTensorQuant_.end()) return it->second;
    return { defaultBits, bundleGroupSize_ };
}

#pragma mark - Layer factories

ESLinear esMakeLinear(const ESWeightLoader & w, const std::string & name, int quantBits, int groupSize) {
    if (w.hasQuantized(name)) {
        auto q = w.quantized(name);
        auto sp = w.quantSpecFor(name, w.bundleBits());
        return ESLinear(q.weight, q.scales, q.biases, sp.bits, sp.groupSize);
    }
    return ESLinear(w.get(name), quantBits, groupSize);
}

ESClippableLinear esMakeClippableLinear(const ESWeightLoader & w, const std::string & prefix) {
    ESLinear lin = esMakeLinear(w, prefix + ".linear.weight", 0, 64);
    if (!w.has(prefix + ".input_min")) return ESClippableLinear(std::move(lin));
    return ESClippableLinear(std::move(lin), w.get(prefix + ".input_min"), w.get(prefix + ".input_max"),
                             w.get(prefix + ".output_min"), w.get(prefix + ".output_max"));
}

ESEmbedding esMakeEmbedding(const ESWeightLoader & w, const std::string & name, int quantEmbedBits, int groupSize) {
    if (w.hasQuantized(name)) {
        auto q = w.quantized(name);
        auto sp = w.quantSpecFor(name, w.bundleEmbedBits());
        if (quantEmbedBits > 0 && quantEmbedBits != sp.bits && !w.bundleLattice()) {
            // Q4-head mode (roadmap P4) — never on a lattice-exact bundle (its head is exact already): re-quantize the bundle's packed embedding/LM head at the
            // requested width (--quant-embed N on a bundle). Dequant->requant from Q8 loses ~nothing
            // vs quantizing from bf16 (Q8's error is tiny against a Q4 bin). The head GEMV reads
            // ~1.50 GB (Q8) vs ~0.79 GB (Q4) per decode token -> ~1.5 ms/token (~+3% decode) for a
            // small top-1 cost — measured via --head-verify. Default (no flag) keeps the bundle's
            // head verbatim; quality-first stays Q8.
            mx::array full = mx::dequantize(q.weight, q.scales, q.biases, sp.groupSize, sp.bits);
            return ESEmbedding(full, quantEmbedBits, sp.groupSize);
        }
        return ESEmbedding(q.weight, q.scales, q.biases, sp.bits, sp.groupSize);
    }
    return ESEmbedding(w.get(name), quantEmbedBits, groupSize);
}

ESEmbedding esMakePleTable(const ESWeightLoader & w, const std::string & name, int quantPleBits, int groupSize) {
    if (w.hasQuantized(name)) {
        auto q = w.quantized(name);
        auto sp = w.quantSpecFor(name, w.bundlePleBits());
        if (quantPleBits > 0 && quantPleBits != sp.bits && !w.bundleLattice()) {
            // Re-quantize the bundle's packed table (never on a lattice-exact bundle) at the requested width (--quant-ple N on a
            // bundle), same dequant->requant argument as the Q4-head path above.
            mx::array full = mx::dequantize(q.weight, q.scales, q.biases, sp.groupSize, sp.bits);
            return ESEmbedding(full, quantPleBits, sp.groupSize);
        }
        return ESEmbedding(q.weight, q.scales, q.biases, sp.bits, sp.groupSize);
    }
    return ESEmbedding(w.get(name), quantPleBits, groupSize);
}

ESExperts esMakeExperts(const ESWeightLoader & w, const std::string & gateUpName,
                        const std::string & downName, int quantBits, int groupSize) {
    if (w.hasQuantized(gateUpName)) {
        auto g = w.quantized(gateUpName);
        auto d = w.quantized(downName);
        auto sp = w.quantSpecFor(gateUpName, w.bundleBits());
        return ESExperts(g.weight, g.scales, g.biases, d.weight, d.scales, d.biases,
                         sp.bits, sp.groupSize);
    }
    return ESExperts(w.get(gateUpName), w.get(downName), quantBits, groupSize);
}

#pragma mark - Quantized bundle export

static bool octEndsWith(const std::string & s, const std::string & suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// The projections the runtime quantizes (must mirror the layer constructors:
// ESAttention q/k/v/o, ESMLPBlock gate/up/down, ESExperts gate_up/down). The
// round-trip conformance test guards against drift from this list.
static bool octIsLayerProjQuant(const std::string & name) {
    static const char * kSfx[] = {
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "experts.gate_up_proj", "experts.down_proj",
    };
    for (const char * s : kSfx) if (octEndsWith(name, s)) return true;
    return false;
}

static void octCopyIfPresent(NSFileManager * fm, NSString * srcDir, NSString * dstDir, NSString * file) {
    NSString * src = [srcDir stringByAppendingPathComponent:file];
    if ([fm fileExistsAtPath:src]) {
        // Copy bytes (not the link): HF cache snapshots symlink into ../../blobs, and a
        // preserved relative symlink breaks once the package is moved out of the cache.
        // dataWithContentsOfFile follows the symlink, so the package holds a real file.
        NSData * data = [NSData dataWithContentsOfFile:src];
        if (data) [data writeToFile:[dstDir stringByAppendingPathComponent:file] atomically:YES];
    }
}

#pragma mark - QAT lattice-exact quantization (int4 g32, learned step)

// Checkpoint structure (measured on google/gemma-4-31B-it-qat-q4_0-unquantized, 2026-10-09):
// every quantized tensor is, per 32-element block along the input dim, bf16(k * d) with integer
// codes k in [-8, 7] and a per-block step d that is NOT a function of the block's absmax -- it is
// the QAT-learned scale, so the extreme code present is 8/7 in ~60%/~38% of blocks and smaller in
// the rest. d is recovered from the structure: the smallest K in 1..8 for which absmax/K makes
// every element a near-integer multiple with codes in range (the absmax codes to +-K; a larger K
// would need an all-even block, which merely picks a finer step that is still exact). The step
// is then refined by least squares and snapped to the bf16 value that reproduces the most stored
// bf16 weights (the stored values are bf16 roundings of k*d, so no single bf16 step hits all of
// them: ~90.5% bit-exact, 100% within one bf16 ulp is the ceiling for this checkpoint).
std::vector<mx::array> quantizeQ4Lattice(const mx::array & wIn, ESLatticeFit * fit) {
    constexpr int kGroup = 32, kBits = 4, kPerWord = 32 / kBits;  // 8 nibbles per uint32
    constexpr float kTol = 0.06f;  // |w/d - round| noise bound is ~0.03 (bf16 on w and on absmax)
    const int in = wIn.shape(-1);
    if (in % kGroup != 0)
        throw std::runtime_error("quantizeQ4Lattice: last dim " + std::to_string(in) + " not a multiple of 32");
    mx::Shape lead(wIn.shape().begin(), wIn.shape().end() - 1);  // [..., ] without `in`

    // Blocks [..., in/32, 32] in f32 (the arithmetic below must not round in bf16).
    mx::Shape blk = lead; blk.push_back(in / kGroup); blk.push_back(kGroup);
    mx::array wb  = mx::reshape(wIn, blk);
    mx::array w32 = mx::astype(wb, mx::float32);
    const mx::array zero(0.0f), one(1.0f);

    // 1. Recover the step: smallest K with absmax/K a consistent int4 lattice.
    mx::array am = mx::max(mx::abs(w32), -1, /*keepdims=*/true);           // [..., in/32, 1]
    am = mx::where(mx::equal(am, zero), one, am);                             // all-zero block
    mx::array chosen = mx::zeros_like(am), d = mx::zeros_like(am);
    for (int K = 1; K <= 8; ++K) {
        mx::array dK = mx::divide(am, mx::array((float) K));
        mx::array r  = mx::divide(w32, dK);
        mx::array k  = mx::round(r);
        mx::array ok = mx::logical_and(
            mx::all(mx::less(mx::abs(mx::subtract(r, k)), mx::array(kTol)), -1, true),
            mx::logical_and(mx::all(mx::greater_equal(k, mx::array(-8.0f)), -1, true),
                            mx::all(mx::less_equal(k, mx::array(7.0f)), -1, true)));
        ok = mx::logical_and(ok, mx::equal(chosen, zero));
        chosen = mx::where(ok, mx::array((float) K), chosen);
        d      = mx::where(ok, dK, d);
    }
    d = mx::where(mx::equal(d, zero), mx::divide(am, mx::array(8.0f)), d);  // unresolved: best effort

    // 2. Codes on the recovered step; least-squares refinement of d from all codes.
    mx::array k = mx::clip(mx::round(mx::divide(w32, d)), mx::array(-8.0f), mx::array(7.0f));
    mx::array kk = mx::maximum(mx::sum(mx::multiply(k, k), -1, true), one);
    mx::array dls = mx::divide(mx::sum(mx::multiply(w32, k), -1, true), kk);
    dls = mx::where(mx::equal(dls, zero), d, dls);

    // 3. Snap to the bf16 step (+-4 ulps around the LS estimate) that reproduces the most stored
    //    weights. The scale is stored in the weight dtype; the kernel applies it in float.
    mx::array baseBits = mx::astype(mx::view(mx::astype(dls, mx::bfloat16), mx::uint16), mx::int32);
    mx::array bestHit = mx::zeros_like(am), bestS = mx::astype(dls, mx::bfloat16);
    for (int off = -4; off <= 4; ++off) {
        mx::array sb  = mx::view(mx::astype(mx::add(baseBits, mx::array(off)), mx::uint16), mx::bfloat16);
        mx::array s32 = mx::astype(sb, mx::float32);
        s32 = mx::where(mx::equal(s32, zero), one, s32);
        mx::array rec = mx::astype(mx::multiply(k, s32), wIn.dtype());
        mx::array hit = mx::astype(mx::sum(mx::astype(mx::equal(rec, wb), mx::int32), -1, true), mx::float32);
        mx::array better = mx::greater(hit, bestHit);
        bestHit = mx::where(better, hit, bestHit);
        bestS   = mx::where(better, sb, bestS);
    }
    mx::array s32 = mx::astype(bestS, mx::float32);

    // 4. Pack 8 nibbles per uint32, element i in bits [4i, 4i+4) (MLX affine layout; the unit test
    //    gates this against mx::dequantize). Nibbles are disjoint, so sum == bitwise-or.
    mx::array q = mx::astype(mx::add(k, mx::array(8.0f)), mx::uint32);     // [..., in/32, 32] in [0,15]
    mx::Shape pk = lead; pk.push_back(in / kPerWord); pk.push_back(kPerWord);
    const uint32_t shiftsV[kPerWord] = {0, 4, 8, 12, 16, 20, 24, 28};
    mx::array shifts(shiftsV, {kPerWord}, mx::uint32);
    mx::array packed = mx::sum(mx::left_shift(mx::reshape(q, pk), shifts), -1);  // [..., in/8] uint32

    // scale = s, bias = -8 s  ->  (k+8) s - 8 s = k s, exact in f32 (both products are exact).
    mx::Shape sc = lead; sc.push_back(in / kGroup);
    mx::array scales = mx::astype(mx::reshape(bestS, sc), wIn.dtype());
    mx::array biases = mx::astype(mx::reshape(mx::multiply(s32, mx::array(-8.0f)), sc), wIn.dtype());

    if (fit) {
        mx::array recon = mx::multiply(k, s32);                              // what the kernel sees
        mx::array exact = mx::equal(mx::astype(recon, wIn.dtype()), wb);     // same bf16 bits
        mx::array err   = mx::abs(mx::subtract(recon, w32));
        mx::array near  = mx::less_equal(err, mx::multiply(mx::abs(w32), mx::array(1.0f / 128.0f)));
        mx::array nExact = mx::sum(mx::astype(exact, mx::int64));
        mx::array nNear  = mx::sum(mx::astype(near,  mx::int64));
        mx::array eMax   = mx::max(err);
        mx::eval(nExact, nNear, eMax);
        fit->total     += (uint64_t) w32.size();
        fit->exact     += (uint64_t) nExact.item<int64_t>();
        fit->near      += (uint64_t) nNear.item<int64_t>();
        fit->maxAbsErr  = std::max(fit->maxAbsErr, eMax.item<float>());
    }
    return {packed, scales, biases};
}

// Tensor class for the scan / export report: the suffix after the last "layers.N." (or the
// whole name for embeddings), so 60 q_proj tensors roll up into one row.
static std::string octTensorClass(const std::string & name) {
    size_t p = name.find("layers.");
    if (p == std::string::npos) return name;
    size_t dot = name.find('.', p + 7);           // skip "layers.N"
    return dot == std::string::npos ? name : name.substr(dot + 1);
}

bool scanQ4Lattice(const std::string & modelDir, std::string * error) {
    try {
        ESModelConfig cfg;  // bf16
        ESWeightLoader loader(modelDir, cfg);
        std::map<std::string, ESLatticeFit> byClass;
        std::map<std::string, int> count;
        ESLatticeFit all;
        std::printf("== QAT int4 lattice scan (g32, codes [-8,7], learned step) ==\n  model : %s\n", modelDir.c_str());
        for (const auto & kv : loader.all()) {
            const std::string & name = kv.first;
            bool cand = name == "embed_tokens.weight" || name == "embed_tokens_per_layer.weight"
                        || octIsLayerProjQuant(name);
            if (!cand) continue;
            ESLatticeFit f;
            (void) quantizeQ4Lattice(kv.second, &f);
            std::string cls = octTensorClass(name);
            ESLatticeFit & c = byClass[cls];
            c.total += f.total; c.exact += f.exact; c.near += f.near;
            c.maxAbsErr = std::max(c.maxAbsErr, f.maxAbsErr);
            count[cls]++;
            all.total += f.total; all.exact += f.exact; all.near += f.near;
            all.maxAbsErr = std::max(all.maxAbsErr, f.maxAbsErr);
        }
        std::printf("  %-36s %7s %14s %10s %10s %12s\n", "tensor class", "tensors", "weights", "exact%", "≤1ulp%", "max|err|");
        for (const auto & kv : byClass) {
            const ESLatticeFit & f = kv.second;
            std::printf("  %-36s %7d %14llu %9.4f%% %9.4f%% %12.3e\n", kv.first.c_str(), count[kv.first],
                        (unsigned long long) f.total, 100.0 * f.exactFrac(), 100.0 * f.nearFrac(), f.maxAbsErr);
        }
        std::printf("  %-36s %7s %14llu %9.4f%% %9.4f%% %12.3e\n", "ALL", "",
                    (unsigned long long) all.total, 100.0 * all.exactFrac(), 100.0 * all.nearFrac(), all.maxAbsErr);
        std::printf("  verdict: %s\n", all.nearFrac() >= 0.999
                    ? "ON the QAT int4 lattice -> export with --export-lattice"
                    : "NOT on the QAT int4 lattice (plain checkpoint) -> export with the affine recipe");
        return true;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return false;
    }
}

bool verifyLatticeBundle(const std::string & modelDir, const std::string & apml, std::string * error) {
    try {
        ESModelConfig cfg;
        ESWeightLoader src(modelDir, cfg);
        ESWeightLoader bun(apml, cfg);
        if (!bun.isBundle()) throw std::runtime_error("not an .apml bundle: " + apml);
        const int gs = bun.bundleGroupSize();
        std::printf("== verify-lattice (bundle dequantized vs source bf16, weight by weight) ==\n"
                    "  bundle : %s\n  source : %s\n  recipe : bits=%d embed_bits=%d ple_bits=%d group=%d\n",
                    apml.c_str(), modelDir.c_str(), bun.bundleBits(), bun.bundleEmbedBits(), bun.bundlePleBits(), gs);
        std::map<std::string, ESLatticeFit> byClass; std::map<std::string, int> count; ESLatticeFit all;
        for (const auto & kv : src.all()) {
            const std::string & name = kv.first;
            if (!bun.hasQuantized(name)) continue;
            int bits = name == "embed_tokens.weight" ? bun.bundleEmbedBits()
                     : name == "embed_tokens_per_layer.weight" ? bun.bundlePleBits() : bun.bundleBits();
            auto q = bun.quantized(name);
            mx::array w32 = mx::astype(kv.second, mx::float32);
            mx::array rec = mx::dequantize(q.weight, q.scales, q.biases, gs, bits);  // f32 math on bf16 inputs
            mx::array rec32 = mx::astype(rec, mx::float32);
            mx::array exact = mx::equal(mx::astype(rec32, kv.second.dtype()), kv.second);
            mx::array err   = mx::abs(mx::subtract(rec32, w32));
            mx::array near  = mx::less_equal(err, mx::multiply(mx::abs(w32), mx::array(1.0f / 128.0f)));
            mx::array nE = mx::sum(mx::astype(exact, mx::int64)), nN = mx::sum(mx::astype(near, mx::int64)), eM = mx::max(err);
            mx::eval(nE, nN, eM);
            ESLatticeFit f; f.total = (uint64_t) w32.size(); f.exact = (uint64_t) nE.item<int64_t>();
            f.near = (uint64_t) nN.item<int64_t>(); f.maxAbsErr = eM.item<float>();
            std::string cls = octTensorClass(name);
            ESLatticeFit & c = byClass[cls];
            c.total += f.total; c.exact += f.exact; c.near += f.near; c.maxAbsErr = std::max(c.maxAbsErr, f.maxAbsErr);
            count[cls]++;
            all.total += f.total; all.exact += f.exact; all.near += f.near; all.maxAbsErr = std::max(all.maxAbsErr, f.maxAbsErr);
        }
        std::printf("  %-36s %7s %14s %10s %10s %12s\n", "tensor class", "tensors", "weights", "exact%", "≤1ulp%", "max|err|");
        for (const auto & kv : byClass) {
            const ESLatticeFit & f = kv.second;
            std::printf("  %-36s %7d %14llu %9.4f%% %9.4f%% %12.3e\n", kv.first.c_str(), count[kv.first],
                        (unsigned long long) f.total, 100.0 * f.exactFrac(), 100.0 * f.nearFrac(), f.maxAbsErr);
        }
        std::printf("  %-36s %7s %14llu %9.4f%% %9.4f%% %12.3e\n", "ALL", "",
                    (unsigned long long) all.total, 100.0 * all.exactFrac(), 100.0 * all.nearFrac(), all.maxAbsErr);
        bool ok = all.nearFrac() >= 0.999;
        std::printf("  %s (gate: >= 99.9%% of weights within one bf16 ulp of the source)\n", ok ? "PASS" : "FAIL");
        return ok;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return false;
    }
}

// Normalize `source.model_id` / `source.revision` so published .apml manifests never leak
// local filesystem paths or macOS usernames:
//   - HF Hub cache paths (`.../models--<org>--<repo>/snapshots/<sha>`) -> `<org>/<repo>` + `<sha>`
//   - Any other absolute/home path (`/Users/.../my-model`) -> basename (`my-model`)
//   - Already-clean repo ids (`google/gemma-4-31b-it`) -> preserved verbatim.
static std::pair<NSString *, NSString *> apNormalizeSourceProvenance(const std::string & rawModelId,
                                                                     const std::string & rawRevision) {
    NSString * mid = [NSString stringWithUTF8String:rawModelId.c_str()] ?: @"";
    NSString * rev = [NSString stringWithUTF8String:rawRevision.c_str()] ?: @"";
    mid = [mid stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    rev = [rev stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    while (mid.length > 1 && [mid hasSuffix:@"/"]) mid = [mid substringToIndex:mid.length - 1];

    NSRange hfRange = [mid rangeOfString:@"models--"];
    if (hfRange.location != NSNotFound) {
        NSString * tail = [mid substringFromIndex:NSMaxRange(hfRange)];
        NSArray<NSString *> * comps = [tail componentsSeparatedByString:@"/"];
        NSString * slug = comps.firstObject ?: @"";
        NSRange sep = [slug rangeOfString:@"--"];
        if (sep.location != NSNotFound) {
            NSString * org  = [slug substringToIndex:sep.location];
            NSString * repo = [slug substringFromIndex:NSMaxRange(sep)];
            if (org.length && repo.length) mid = [NSString stringWithFormat:@"%@/%@", org, repo];
        } else if (slug.length) {
            mid = slug;
        }
        if (rev.length == 0 && comps.count >= 3 && [comps[1] isEqualToString:@"snapshots"] && comps[2].length) {
            rev = comps[2];
        }
        return {mid, rev};
    }

    if ([mid hasPrefix:@"/"] || [mid hasPrefix:@"~/"]) {
        mid = mid.lastPathComponent ?: @"";
    }
    return {mid, rev};
}

bool exportQuantizedBundle(const std::string & modelDir,
                           const std::string & outPackagePath,
                           const ESBundleExportOptions & opts,
                           std::string * error) {
    auto fail = [&](const std::string & msg) { if (error) *error = msg; return false; };

    @autoreleasepool {
        NSFileManager * fm = [NSFileManager defaultManager];
        NSString * dir = [NSString stringWithUTF8String:modelDir.c_str()];

        // config.json must exist; we read model_type for the manifest and copy it verbatim.
        NSString * configPath = [dir stringByAppendingPathComponent:@"config.json"];
        NSData * configData = [NSData dataWithContentsOfFile:configPath];
        if (!configData) return fail("config.json not found in " + modelDir);
        NSString * architecture = @"gemma4";
        if (NSDictionary * cfg = [NSJSONSerialization JSONObjectWithData:configData options:0 error:nil]) {
            if (NSString * mt = cfg[@"model_type"]) architecture = mt;
            else if (NSDictionary * tc = cfg[@"text_config"]) if (NSString * mt2 = tc[@"model_type"]) architecture = mt2;
        }

        // Lattice mode is defined only at 4 bits / group 32 (the q4_0 grid).
        const int groupSize = opts.lattice ? 32 : opts.groupSize;
        const int bits      = opts.lattice ? 4  : opts.bits;
        int embedBitsOut = opts.embedBits, pleBitsOut = opts.pleBits;  // what we actually write
        constexpr double kLatticeAccept = 0.999;                         // near/total to trust the fit

        // Load bf16 weights. Parsed from the checkpoint so a vision_config brings the tower
        // along (vision_tower.* / embed_vision.* stay bf16 and are written into a separate
        // vision.safetensors file when opts.includeVision is true).
        ESModelConfig cfg;  // defaults: computeDtype == bfloat16
        try { cfg = ESModelConfig::fromConfigJSON(modelDir + "/config.json"); cfg.computeDtype = mx::bfloat16; }
        catch (const std::exception &) { cfg = ESModelConfig(); }
        if (!opts.includeVision) cfg.vision.present = false;

        std::unordered_map<std::string, mx::array> textOut;
        std::unordered_map<std::string, mx::array> visionOut;
        std::vector<std::string> textBaseOrder;
        std::map<std::string, ESWeightLoader::QuantSpec> perTensorOverrides;
        std::vector<mx::array> toEval;
        ESLatticeFit latticeAll;
        int latticeExactTensors = 0, latticeFallbackTensors = 0;
        std::vector<std::string> fallbackNames;
        try {
            // Stream: take the tensors out of the loader and drop each source once its quantized
            // form is evaluated, so peak memory is one source tensor + the quantized output.
            std::unordered_map<std::string, mx::array> src = ESWeightLoader(modelDir, cfg).takeAll();
            std::vector<std::string> names;
            names.reserve(src.size());
            for (const auto & kv : src) names.push_back(kv.first);
            std::sort(names.begin(), names.end());
            for (const std::string & name : names) {
                auto it = src.find(name);
                mx::array w = it->second;
                src.erase(it);
                int b = 0;
                bool isEmbed      = name == "embed_tokens.weight";
                bool isPle        = name == "embed_tokens_per_layer.weight";  // elastic PLE table
                bool isVision     = isStrippedVisionName(name);
                bool isGlobalAttn = (opts.globalAttnBits >= 0) && apIsGlobalAttnProj(name, cfg);
                if (isVision) {
                    if (!opts.includeVision) continue;
                    mx::eval(w);
                    visionOut.emplace(name, w);
                    continue;
                }
                textBaseOrder.push_back(name);
                if (isEmbed)           b = opts.embedBits;
                else if (isPle)        b = opts.pleBits;
                else if (isGlobalAttn) b = opts.globalAttnBits;
                else if (octIsLayerProjQuant(name)) b = bits;

                if (b > 0 && opts.lattice && !isGlobalAttn) {
                    // Lattice-exact when the tensor is on the grid; otherwise the affine recipe at
                    // the requested bits (group 32). Evaluated per tensor to bound f32 temporaries.
                    ESLatticeFit f;
                    std::vector<mx::array> parts = quantizeQ4Lattice(w, &f);
                    if (f.nearFrac() >= kLatticeAccept) {
                        latticeExactTensors++;
                        if (isEmbed) embedBitsOut = 4;
                        if (isPle)   pleBitsOut   = 4;
                    } else {
                        latticeFallbackTensors++;
                        fallbackNames.push_back(name);
                        parts = mx::quantize(w, groupSize, b);
                        if (!isEmbed && !isPle && b != bits) {
                            perTensorOverrides.emplace(name, ESWeightLoader::QuantSpec{b, groupSize});
                        }
                    }
                    latticeAll.total += f.total; latticeAll.exact += f.exact; latticeAll.near += f.near;
                    latticeAll.maxAbsErr = std::max(latticeAll.maxAbsErr, f.maxAbsErr);
                    mx::eval(parts);
                    textOut.emplace(name, parts[0]);
                    textOut.emplace(name + ".scales", parts[1]);
                    textOut.emplace(name + ".biases", parts[2]);
                } else if (b > 0) {
                    std::vector<mx::array> parts = mx::quantize(w, groupSize, b);  // {w_q, scales, biases}
                    textOut.emplace(name, parts[0]);
                    textOut.emplace(name + ".scales", parts[1]);
                    textOut.emplace(name + ".biases", parts[2]);
                    if (isGlobalAttn && b != bits) {
                        perTensorOverrides.emplace(name, ESWeightLoader::QuantSpec{b, groupSize});
                    }
                    toEval.push_back(parts[0]); toEval.push_back(parts[1]); toEval.push_back(parts[2]);
                } else {
                    mx::eval(w);
                    textOut.emplace(name, w);
                }
            }
            mx::eval(toEval);
        } catch (const std::exception & e) {
            return fail(std::string("weight load/quantize failed: ") + e.what());
        }
        const bool hasVision = !visionOut.empty();
        if (opts.lattice) {
            std::printf("  lattice: %d tensors exact, %d fallback (affine g32); weights on-lattice "
                        "exact %.4f%%, within 1 ulp %.4f%%, max|err| %.3e\n",
                        latticeExactTensors, latticeFallbackTensors,
                        100.0 * latticeAll.exactFrac(), 100.0 * latticeAll.nearFrac(), latticeAll.maxAbsErr);
            for (const std::string & n : fallbackNames) std::printf("    fallback: %s\n", n.c_str());
            if (embedBitsOut != opts.embedBits)
                std::printf("  lattice: embed_tokens on the grid -> stored exact at 4 bits (embed_bits=4)\n");
            if (pleBitsOut != opts.pleBits)
                std::printf("  lattice: PLE table on the grid -> stored exact at 4 bits (ple_bits=4)\n");
        }

        // Assemble the package in a hidden sibling directory on the SAME volume as `outPath`
        // so the final move/replace is a true O(1) atomic rename even on external SSDs, and
        // clean up the temp directory automatically on any error path.
        NSString * outPath = [[NSString stringWithUTF8String:outPackagePath.c_str()] stringByStandardizingPath];
        NSString * parentDir = [outPath stringByDeletingLastPathComponent];
        if (!parentDir.length) parentDir = @".";
        NSError * ferr = nil;
        if (![fm createDirectoryAtPath:parentDir withIntermediateDirectories:YES attributes:nil error:&ferr])
            return fail(std::string("mkdir parent dir failed: ") + ferr.localizedDescription.UTF8String);

        NSString * tmpRoot = [parentDir stringByAppendingPathComponent:
                              [@".apml-tmp-" stringByAppendingString:[[NSUUID UUID] UUIDString]]];
        struct TempDirGuard {
            NSFileManager * fm;
            NSString * path;
            bool armed = true;
            ~TempDirGuard() { if (armed && path.length) [fm removeItemAtPath:path error:nil]; }
        } tmpGuard{fm, tmpRoot, true};

        NSString * variant = [NSString stringWithUTF8String:opts.variantId.c_str()];
        NSString * variantDir = [[tmpRoot stringByAppendingPathComponent:@"weights"]
                                 stringByAppendingPathComponent:variant];
        if (![fm createDirectoryAtPath:variantDir withIntermediateDirectories:YES attributes:nil error:&ferr])
            return fail(std::string("mkdir temp package failed: ") + ferr.localizedDescription.UTF8String);

        // Text weights: shard into ~4 GiB files (`text-00001-of-0000N.safetensors`) when total
        // exceeds `opts.shardMaxBytes` (keeping each base tensor + .scales + .biases together),
        // or write a single `model.safetensors` below the threshold.
        std::unordered_map<std::string, std::string> meta = {
            {"apertura.kind", "apertura-model"},
            {"apertura.bits", std::to_string(bits)},
            {"apertura.group_size", std::to_string(groupSize)},
            {"apertura.embed_bits", std::to_string(embedBitsOut)},
            {"apertura.ple_bits", std::to_string(pleBitsOut)},
        };
        if (opts.lattice) meta.emplace("apertura.lattice", "qat-int4-g32");

        auto groupBytes = [&](const std::string & base) -> size_t {
            size_t nb = 0;
            if (auto it = textOut.find(base); it != textOut.end()) nb += it->second.nbytes();
            if (auto it = textOut.find(base + ".scales"); it != textOut.end()) nb += it->second.nbytes();
            if (auto it = textOut.find(base + ".biases"); it != textOut.end()) nb += it->second.nbytes();
            return nb;
        };
        size_t totalTextBytes = 0;
        for (const std::string & base : textBaseOrder) totalTextBytes += groupBytes(base);

        NSMutableArray<NSString *> * textFileNames = [NSMutableArray array];
        std::vector<std::string> textFilePaths;
        unsigned long long approxBytes = 0;
        auto addFileSize = [&](NSString * p) {
            NSDictionary * attrs = [fm attributesOfItemAtPath:p error:nil];
            approxBytes += [attrs[NSFileSize] unsignedLongLongValue];
        };

        try {
            if (opts.shardMaxBytes > 0 && totalTextBytes > opts.shardMaxBytes) {
                std::vector<std::vector<std::string>> shards;
                size_t curBytes = 0;
                for (const std::string & base : textBaseOrder) {
                    size_t gb = groupBytes(base);
                    if (shards.empty() || (curBytes > 0 && curBytes + gb > opts.shardMaxBytes)) {
                        shards.emplace_back();
                        curBytes = 0;
                    }
                    shards.back().push_back(base);
                    curBytes += gb;
                }
                const int nShards = (int) shards.size();
                for (int si = 0; si < nShards; ++si) {
                    char fname[64];
                    std::snprintf(fname, sizeof(fname), "text-%05d-of-%05d.safetensors", si + 1, nShards);
                    NSString * fn = @(fname);
                    NSString * full = [variantDir stringByAppendingPathComponent:fn];
                    std::unordered_map<std::string, mx::array> shardMap;
                    for (const std::string & base : shards[si]) {
                        for (const std::string & k : {base, base + ".scales", base + ".biases"}) {
                            auto it = textOut.find(k);
                            if (it != textOut.end()) shardMap.emplace(k, it->second);
                        }
                    }
                    mx::save_safetensors([full UTF8String], shardMap, meta);
                    [textFileNames addObject:fn];
                    textFilePaths.push_back([full UTF8String]);
                    addFileSize(full);
                }
            } else {
                NSString * full = [variantDir stringByAppendingPathComponent:@"model.safetensors"];
                mx::save_safetensors([full UTF8String], textOut, meta);
                [textFileNames addObject:@"model.safetensors"];
                textFilePaths.push_back([full UTF8String]);
                addFileSize(full);
            }
        } catch (const std::exception & e) {
            return fail(std::string("save_safetensors (text) failed: ") + e.what());
        }

        // Separate vision weights (`vision.safetensors`, bf16) when present.
        NSMutableArray<NSString *> * visionFileNames = [NSMutableArray array];
        std::vector<std::string> visionFilePaths;
        if (hasVision) {
            NSString * vFull = [variantDir stringByAppendingPathComponent:@"vision.safetensors"];
            std::unordered_map<std::string, std::string> vmeta = {
                {"apertura.kind", "apertura-vision"},
                {"apertura.precision", "bf16"},
            };
            try {
                mx::save_safetensors([vFull UTF8String], visionOut, vmeta);
            } catch (const std::exception & e) {
                return fail(std::string("save_safetensors (vision) failed: ") + e.what());
            }
            [visionFileNames addObject:@"vision.safetensors"];
            visionFilePaths.push_back([vFull UTF8String]);
            addFileSize(vFull);
        }

        // Detailed quantization.json (alongside weights: defaults + lattice stats + per_tensor).
        NSMutableDictionary * quantDetail = [@{ @"scheme": @"mlx-affine",
                                                @"bits": @(bits),
                                                @"group_size": @(groupSize),
                                                @"embed_bits": @(embedBitsOut),
                                                @"ple_bits": @(pleBitsOut) } mutableCopy];
        if (opts.lattice) {
            quantDetail[@"lattice"] = @"qat-int4-g32";
            quantDetail[@"lattice_exact_tensors"]    = @(latticeExactTensors);
            quantDetail[@"lattice_fallback_tensors"] = @(latticeFallbackTensors);
            quantDetail[@"lattice_exact_weights_pct"] = @(100.0 * latticeAll.exactFrac());
            quantDetail[@"lattice_near_weights_pct"]  = @(100.0 * latticeAll.nearFrac());
        }
        if (!perTensorOverrides.empty()) {
            NSMutableDictionary * ptDict = [NSMutableDictionary dictionaryWithCapacity:perTensorOverrides.size()];
            for (const auto & kv : perTensorOverrides) {
                ptDict[@(kv.first.c_str())] = @{ @"bits": @(kv.second.bits),
                                                 @"group_size": @(kv.second.groupSize) };
            }
            quantDetail[@"per_tensor"] = ptDict;
        }
        NSData * quantDetailData = [NSJSONSerialization dataWithJSONObject:quantDetail
                                                                   options:NSJSONWritingPrettyPrinted error:nil];
        [quantDetailData writeToFile:[variantDir stringByAppendingPathComponent:@"quantization.json"] atomically:YES];

        // Concise summary inside manifest.json (keeps manifest clean; details live in quantization.json).
        NSMutableDictionary * quantSummary = [@{ @"scheme": @"mlx-affine",
                                                 @"bits": @(bits),
                                                 @"group_size": @(groupSize),
                                                 @"embed_bits": @(embedBitsOut),
                                                 @"ple_bits": @(pleBitsOut) } mutableCopy];
        if (opts.lattice) quantSummary[@"lattice"] = @"qat-int4-g32";
        if (!perTensorOverrides.empty()) quantSummary[@"mixed_precision"] = @YES;

        // Split rename-invariant fingerprints.
        std::string textFp = apSafetensorsHeaderFingerprint(textFilePaths, configData, quantDetailData);
        std::string visionFp = hasVision ? apSafetensorsHeaderFingerprint(visionFilePaths, nil, nil) : "";

        // ISO-8601 UTC creation stamp + bundle stem name.
        NSISO8601DateFormatter * iso = [[NSISO8601DateFormatter alloc] init];
        NSString * createdStr = [iso stringFromDate:[NSDate date]] ?: @"";
        NSString * bundleName = [[outPath lastPathComponent] stringByDeletingPathExtension];

        NSMutableDictionary * variantEntry = [@{
            @"id": variant, @"runtime": @"mlx",
            @"path": [@"weights/" stringByAppendingString:variant],
            @"precision": [NSString stringWithFormat:@"q%d", bits],
            @"quantization": quantSummary,
            @"files": textFileNames,
            @"text_fingerprint": @(textFp.c_str()),
            @"approx_bytes": @(approxBytes),
        } mutableCopy];
        if (hasVision) {
            variantEntry[@"vision_files"] = visionFileNames;
            variantEntry[@"vision_fingerprint"] = @(visionFp.c_str());
        }

        auto [normModelId, normRevision] = apNormalizeSourceProvenance(opts.sourceModelId, opts.sourceRevision);
        NSMutableDictionary * manifest = [@{
            @"format_version": @1,
            @"kind": @"apertura-model",
            @"name": bundleName.length ? bundleName : @"apertura-model",
            @"created": createdStr,
            @"architecture": architecture,
            @"modalities": hasVision ? @[@"text", @"vision"] : @[@"text"],
            @"config": @"config.json",
            @"tokenizer": @{ @"file": @"tokenizer.json", @"kind": @"huggingface-tokenizers" },
            @"source": @{ @"model_id": normModelId,
                          @"revision": normRevision },
            @"default_variant": variant,
            @"variants": @[variantEntry],
        } mutableCopy];
        if ([fm fileExistsAtPath:[dir stringByAppendingPathComponent:@"chat_template.jinja"]])
            manifest[@"chat_template"] = @"chat_template.jinja";
        NSData * manifestData = [NSJSONSerialization dataWithJSONObject:manifest
                                                              options:NSJSONWritingPrettyPrinted error:&ferr];
        if (!manifestData) return fail("manifest serialization failed");
        [manifestData writeToFile:[tmpRoot stringByAppendingPathComponent:@"manifest.json"] atomically:YES];

        // Copy the natural-format auxiliary members.
        octCopyIfPresent(fm, dir, tmpRoot, @"config.json");
        octCopyIfPresent(fm, dir, tmpRoot, @"tokenizer.json");
        octCopyIfPresent(fm, dir, tmpRoot, @"chat_template.jinja");
        octCopyIfPresent(fm, dir, tmpRoot, @"generation_config.json");

        // Move into place atomically (same volume -> rename, never a 19 GB cross-volume copy).
        NSURL * tmpURL = [NSURL fileURLWithPath:tmpRoot];
        NSURL * outURL = [NSURL fileURLWithPath:outPath];
        if ([fm fileExistsAtPath:outPath]) {
            if (![fm replaceItemAtURL:outURL withItemAtURL:tmpURL backupItemName:nil
                              options:0 resultingItemURL:nil error:&ferr])
                return fail(std::string("atomic replace failed: ") + ferr.localizedDescription.UTF8String);
        } else if (![fm moveItemAtURL:tmpURL toURL:outURL error:&ferr]) {
            return fail(std::string("move into place failed: ") + ferr.localizedDescription.UTF8String);
        }
        tmpGuard.armed = false;
        return true;
    }
}

bool attachVisionToBundle(const std::string & hfModelDir,
                          const std::string & bundlePath,
                          std::string * error) {
    auto fail = [&](const std::string & msg) { if (error) *error = msg; return false; };
    @autoreleasepool {
        NSFileManager * fm = [NSFileManager defaultManager];
        NSString * bdir = [[NSString stringWithUTF8String:bundlePath.c_str()] stringByStandardizingPath];
        NSString * mPath = [bdir stringByAppendingPathComponent:@"manifest.json"];
        NSData * md = [NSData dataWithContentsOfFile:mPath];
        NSDictionary * manifestIn = md ? [NSJSONSerialization JSONObjectWithData:md options:0 error:nil] : nil;
        if (![manifestIn isKindOfClass:NSDictionary.class] || ![manifestIn[@"kind"] isEqual:@"apertura-model"])
            return fail("attachVisionToBundle: not a valid .apml bundle at " + bundlePath);

        NSString * defId = manifestIn[@"default_variant"];
        NSArray * variantsIn = [manifestIn[@"variants"] isKindOfClass:NSArray.class] ? manifestIn[@"variants"] : nil;
        NSInteger defIdx = NSNotFound;
        for (NSInteger i = 0; i < (NSInteger)variantsIn.count; ++i) {
            if ([variantsIn[i][@"id"] isEqual:defId]) { defIdx = i; break; }
        }
        if (defIdx == NSNotFound) return fail("attachVisionToBundle: default_variant not found in manifest");
        NSDictionary * vIn = variantsIn[defIdx];
        NSString * vpath = vIn[@"path"];
        if (![vpath isKindOfClass:NSString.class] || !vpath.length)
            return fail("attachVisionToBundle: variant missing path");

        // Extract ONLY vision tensors from hfModelDir (never loading text shards!).
        NSString * hdir = [NSString stringWithUTF8String:hfModelDir.c_str()];
        NSData * idxData = [NSData dataWithContentsOfFile:[hdir stringByAppendingPathComponent:@"model.safetensors.index.json"]];
        std::set<std::string> shards;
        if (idxData) {
            NSDictionary * wmap = [NSJSONSerialization JSONObjectWithData:idxData options:0 error:nil][@"weight_map"];
            for (NSString * wname in wmap) {
                std::string n([wname UTF8String]);
                if (isVisionName(n)) shards.insert([wmap[wname] UTF8String]);
            }
        } else {
            shards.insert("model.safetensors");
        }
        if (shards.empty()) return fail("attachVisionToBundle: no vision tensors found in " + hfModelDir);

        std::unordered_map<std::string, mx::array> visionOut;
        try {
            for (const std::string & shard : shards) {
                NSString * sp = [hdir stringByAppendingPathComponent:@(shard.c_str())];
                auto loaded = mx::load_safetensors([sp UTF8String]);
                for (auto & kv : loaded.first) {
                    if (!isVisionName(kv.first)) continue;
                    std::string key = kv.first.substr(kModelPrefix.size());
                    mx::array t = mx::astype(kv.second, mx::bfloat16);
                    mx::eval(t);
                    visionOut.emplace(std::move(key), std::move(t));
                }
            }
        } catch (const std::exception & e) {
            return fail(std::string("attachVisionToBundle: failed reading vision weights: ") + e.what());
        }
        if (visionOut.empty()) return fail("attachVisionToBundle: zero vision tensors extracted from " + hfModelDir);

        // Write vision.safetensors atomically via sibling temp inside weights/<variant>/.
        NSString * variantDir = [bdir stringByAppendingPathComponent:vpath];
        NSString * finalVPath = [variantDir stringByAppendingPathComponent:@"vision.safetensors"];
        NSString * tmpVPath   = [variantDir stringByAppendingPathComponent:
                                 [NSString stringWithFormat:@".tmp-%@-vision.safetensors", [[NSUUID UUID] UUIDString]]];
        std::unordered_map<std::string, std::string> vmeta = {
            {"apertura.kind", "apertura-vision"},
            {"apertura.precision", "bf16"},
        };
        try {
            mx::save_safetensors([tmpVPath UTF8String], visionOut, vmeta);
        } catch (const std::exception & e) {
            [fm removeItemAtPath:tmpVPath error:nil];
            return fail(std::string("attachVisionToBundle: save_safetensors failed: ") + e.what());
        }
        NSError * ferr = nil;
        if ([fm fileExistsAtPath:finalVPath]) {
            if (![fm replaceItemAtURL:[NSURL fileURLWithPath:finalVPath]
                        withItemAtURL:[NSURL fileURLWithPath:tmpVPath]
                       backupItemName:nil options:0 resultingItemURL:nil error:&ferr]) {
                [fm removeItemAtPath:tmpVPath error:nil];
                return fail(std::string("attachVisionToBundle: replace failed: ") + ferr.localizedDescription.UTF8String);
            }
        } else if (![fm moveItemAtPath:tmpVPath toPath:finalVPath error:&ferr]) {
            [fm removeItemAtPath:tmpVPath error:nil];
            return fail(std::string("attachVisionToBundle: move failed: ") + ferr.localizedDescription.UTF8String);
        }

        // Compute fingerprints + updated approx_bytes without touching text files.
        std::vector<std::string> textPaths;
        unsigned long long totalBytes = 0;
        for (id fObj in (NSArray *)vIn[@"files"]) {
            if (![fObj isKindOfClass:NSString.class]) continue;
            NSString * p = [variantDir stringByAppendingPathComponent:(NSString *)fObj];
            textPaths.push_back([p UTF8String]);
            totalBytes += [[fm attributesOfItemAtPath:p error:nil][NSFileSize] unsignedLongLongValue];
        }
        totalBytes += [[fm attributesOfItemAtPath:finalVPath error:nil][NSFileSize] unsignedLongLongValue];

        NSData * cfgData = [NSData dataWithContentsOfFile:[bdir stringByAppendingPathComponent:@"config.json"]];
        NSData * qData   = [NSData dataWithContentsOfFile:[variantDir stringByAppendingPathComponent:@"quantization.json"]];
        std::string textFp   = apSafetensorsHeaderFingerprint(textPaths, cfgData, qData);
        std::string visionFp = apSafetensorsHeaderFingerprint({[finalVPath UTF8String]}, nil, nil);

        NSMutableDictionary * manifestOut = [manifestIn mutableCopy];
        NSMutableArray * variantsOut = [variantsIn mutableCopy];
        NSMutableDictionary * vOut = [vIn mutableCopy];
        vOut[@"vision_files"] = @[@"vision.safetensors"];
        vOut[@"vision_fingerprint"] = @(visionFp.c_str());
        if (![vOut[@"text_fingerprint"] isKindOfClass:NSString.class])
            vOut[@"text_fingerprint"] = @(textFp.c_str());
        vOut[@"approx_bytes"] = @(totalBytes);
        variantsOut[defIdx] = vOut;
        manifestOut[@"variants"] = variantsOut;
        manifestOut[@"modalities"] = @[@"text", @"vision"];

        NSData * mOutData = [NSJSONSerialization dataWithJSONObject:manifestOut
                                                            options:NSJSONWritingPrettyPrinted error:&ferr];
        if (!mOutData || ![mOutData writeToFile:mPath atomically:YES])
            return fail("attachVisionToBundle: failed writing updated manifest.json");
        return true;
    }
}

}  // namespace es
