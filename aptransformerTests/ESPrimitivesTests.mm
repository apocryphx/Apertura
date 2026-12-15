//  ESPrimitivesTests — fast, weight-free unit tests for the MLX math primitives.
//
//  The full 31B forward-pass / generation conformance is exercised by the AperturaResearch
//  CLI driver (it loads the 58 GB model + PyTorch fixtures and gates on argmax/greedy match —
//  too heavy for a per-run XCTest). These tests cover the pure primitives that need no weights
//  and run in milliseconds: rotate_half, gelu_pytorch_tanh, RMSNorm, repeat_kv, RoPE structure,
//  and the proportional-RoPE (p-RoPE) zero-frequency tail.

#import <XCTest/XCTest.h>
#include "mlx/mlx.h"
#include "ESOps.h"
#include "ESRMSNorm.h"
#include "ESRotaryEmbedding.h"
#include "ESLinear.h"
#include "ESRouter.h"
#include "ESWeightLoader.h"
#include "ESSampler.h"
#include "ESDecodeAttn.h"
#include "ESKVCache.h"
#include "ESMemoryBank.h"
#include "ESImagePreprocessor.h"
#import <ImageIO/ImageIO.h>
#include "mlx/random.h"
#import <Foundation/Foundation.h>

namespace mx = mlx::core;
using namespace es;

static float maxAbsDiff(const mx::array & a, const mx::array & b) {
    mx::array d = mx::max(mx::abs(mx::subtract(mx::astype(a, mx::float32), mx::astype(b, mx::float32))));
    mx::eval(d);
    return d.item<float>();
}

@interface ESPrimitivesTests : XCTestCase
@end

@implementation ESPrimitivesTests

- (void)testRotateHalf {
    // rotate_half([1,2,3,4]) = [-3,-4,1,2]
    float in[] = {1, 2, 3, 4};
    mx::array x(in, {1, 4}, mx::float32);
    mx::array got = rotateHalf(x);
    float exp[] = {-3, -4, 1, 2};
    mx::array ref(exp, {1, 4}, mx::float32);
    XCTAssertLessThan(maxAbsDiff(got, ref), 1e-6f);
}

- (void)testGeluTanhMatchesFormula {
    float in[] = {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f};
    mx::array x(in, {5}, mx::float32);
    mx::array got = geluTanh(x);
    mx::eval(got);
    const float * g = got.data<float>();
    for (int i = 0; i < 5; ++i) {
        double v = in[i];
        double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
        double ref = 0.5 * v * (1.0 + std::tanh(inner));
        XCTAssertLessThanOrEqual(std::fabs(g[i] - ref), 1e-5, @"gelu mismatch at %d", i);
    }
}

// The model computes in bf16, and testGeluTanhMatchesFormula above passes f32 input — so
// lit() produced f32 constants there and a whole class of bug was invisible to it. Evaluating
// the gelu expression in bf16 quantises its OWN constants (0.7978845608 -> 0.796875, 1.3e-3
// relative; 0.044715 -> 0.0446777, 8.3e-4). That is not rounding error but a different
// function, biased identically for every element and compounding across 60 layers. It shipped
// until per-op conformance caught it (aba63f0).
//
// Comparing bf16 output against a double-precision reference does NOT isolate this: for
// negative x the expression 1+tanh(inner) is a difference of near-equal numbers, so
// intermediate precision alone moves the result by more than a ULP and swamps the signal.
// Instead hold precision constant and vary only the input dtype: geluTanh must give the same
// answer whether it is handed bf16 or the identical values as f32. It does when it upcasts
// internally with exact constants, and does not when the constants follow the input dtype.
- (void)testGeluTanhBf16DoesNotQuantiseItsConstants {
    const int N = 512;
    std::vector<float> in(N);
    for (int i = 0; i < N; ++i) in[i] = -6.0f + 12.0f * (float) i / (float) (N - 1);

    mx::array xb = mx::astype(mx::array(in.data(), {N}, mx::float32), mx::bfloat16);
    mx::array viaBf16 = mx::astype(geluTanh(xb), mx::float32);
    // same values, f32 input: constants cannot be quantised on this path
    mx::array viaF32  = mx::astype(mx::astype(geluTanh(mx::astype(xb, mx::float32)),
                                              mx::bfloat16), mx::float32);
    mx::eval(viaBf16, viaF32);

    const float * a = viaBf16.data<float>();
    const float * b = viaF32.data<float>();
    int same = 0;
    for (int i = 0; i < N; ++i) if (a[i] == b[i]) same++;
    double pct = 100.0 * (double) same / (double) N;
    XCTAssertGreaterThanOrEqual(pct, 99.0,
        @"geluTanh disagrees with itself across input dtype on %.1f%% of values — the bf16 "
        @"path is quantising its constants (a correct implementation upcasts internally)", 100.0 - pct);
}

- (void)testRMSNormUnitWeightNormalizes {
    // With weight=1, output should have unit RMS (within eps).
    int d = 8;
    std::vector<float> xv(d), wv(d, 1.0f);
    for (int i = 0; i < d; ++i) xv[i] = (float) (i - 3);  // some spread, nonzero
    mx::array x(xv.data(), {1, d}, mx::float32);
    mx::array w(wv.data(), {d}, mx::float32);
    ESRMSNorm norm(w, 1e-6f);
    mx::array y = norm.forward(x);
    mx::array ms = mx::mean(mx::multiply(y, y), -1, true);  // mean square of output
    mx::eval(ms);
    XCTAssertLessThanOrEqual(std::fabs(ms.item<float>() - 1.0f), 1e-3f);
}

- (void)testRMSNormWeightless {
    int d = 4;
    float xv[] = {2, 2, 2, 2};
    mx::array x(xv, {1, d}, mx::float32);
    ESRMSNorm norm(1e-6f);  // with_scale = false
    mx::array y = norm.forward(x);
    mx::eval(y);
    const float * p = y.data<float>();
    for (int i = 0; i < d; ++i) XCTAssertLessThanOrEqual(std::fabs(p[i] - 1.0f), 1e-3f);
}

- (void)testRepeatKVOrder {
    // [h0, h1] with nrep 2 -> [h0, h0, h1, h1]  (contiguous per kv head)
    float in[] = {0, 1};  // 2 kv heads, seq 1, dim 1
    mx::array x(in, {2, 1, 1}, mx::float32);
    mx::array got = repeatKV(x, 2);
    mx::eval(got);
    XCTAssertEqual(got.shape(0), 4);
    const float * p = got.data<float>();
    float exp[] = {0, 0, 1, 1};
    for (int i = 0; i < 4; ++i) XCTAssertEqual(p[i], exp[i]);
}

- (void)testLocalRoPEFullRotation {
    // Local RoPE (full rotation): at position 0, cos=1, sin=0 -> identity on any input.
    int hd = 8;
    ESRotaryEmbedding rope(hd, 10000.0f, /*partial=*/1.0f, mx::float32);
    auto cs = rope.cosSin(1, 0);
    mx::eval(cs.first, cs.second);
    // pos 0 -> all angles 0 -> cos all 1, sin all 0
    XCTAssertLessThan(maxAbsDiff(cs.first, mx::ones({1, hd}, mx::float32)), 1e-6f);
    XCTAssertLessThan(maxAbsDiff(cs.second, mx::zeros({1, hd}, mx::float32)), 1e-6f);
}

- (void)testFusedGeluMatchesManual {
    // Phase-2 fused micro-op must be bit-identical to the research path.
    mx::array x = mx::random::normal({64}, mx::float32);
    XCTAssertLessThan(maxAbsDiff(geluTanhFused(x), geluTanh(x)), 1e-6f);
}

- (void)testFusedRMSNormMatchesManual {
    // fused = mx::fast::rms_norm; unfused = manual f32. Agree within the bf16/f32 floor.
    int d = 5376;
    mx::array x = mx::random::normal({3, d}, mx::float32);
    mx::array w = mx::random::normal({d}, mx::float32);
    ESRMSNorm manual(w, 1e-6f, /*fused=*/false);
    ESRMSNorm fused(w, 1e-6f, /*fused=*/true);
    XCTAssertLessThan(maxAbsDiff(manual.forward(x), fused.forward(x)), 1e-4f);
}

- (void)testQuantizedLinearCloseToBf16 {
    // Phase-4: 8-bit affine quantized linear stays close to the bf16 matmul.
    int out = 128, in = 256;
    mx::array w = mx::random::normal({out, in}, mx::float32);
    mx::array x = mx::random::normal({4, in}, mx::float32);
    ESLinear full(w, /*quantBits=*/0, 64);
    ESLinear q8(w, /*quantBits=*/8, 64);
    mx::array yf = full.forward(x);
    mx::array yq = q8.forward(x);
    mx::array scale = mx::max(mx::abs(yf));
    mx::eval(scale);
    XCTAssertLessThan(maxAbsDiff(yf, yq), 0.05f * scale.item<float>());  // <5% of peak
}

- (void)testMoERouterTopKWeights {
    // Router output W [seq, E] must have exactly topK nonzeros per row, and (without per-expert
    // scaling, i.e. scale=ones) those weights renormalize to sum 1 per token.
    int H = 64, E = 16, K = 4, seq = 3;
    mx::array proj  = mx::random::normal({E, H}, mx::float32);
    mx::array scale = mx::ones({H}, mx::float32);
    mx::array pes   = mx::ones({E}, mx::float32);          // per-expert scale = 1 -> weights sum to 1
    es::ESRouter router(proj, scale, pes, E, K, H, 1e-6f, mx::float32);
    mx::array x = mx::random::normal({seq, H}, mx::float32);
    mx::array W = router.routeWeights(x);                  // [seq, E]
    XCTAssertEqual(W.shape(0), seq); XCTAssertEqual(W.shape(1), E);
    mx::array nonzero = mx::sum(mx::astype(mx::greater(W, mx::array(0.0f)), mx::int32), -1);  // per row
    mx::array rowsum  = mx::sum(W, -1);
    mx::eval(nonzero, rowsum);
    for (int s = 0; s < seq; ++s) {
        XCTAssertEqual(nonzero.data<int>()[s], K, @"row %d should route to exactly K experts", s);
        XCTAssertLessThanOrEqual(std::fabs(rowsum.data<float>()[s] - 1.0f), 1e-4, @"weights sum to 1");
    }
}

- (void)testProportionalRoPEZeroTail {
    // Global p-RoPE: headDim 512, partial 0.25 -> 64 real freqs, 192 zeros.
    // At a nonzero position, the zero-frequency dims must have cos=1, sin=0 (no rotation).
    int hd = 512;
    ESRotaryEmbedding rope(hd, 1000000.0f, 0.25f, mx::float32);
    auto cs = rope.cosSin(2, 0);
    mx::array cos = cs.first, sin = cs.second;  // [2, 512]
    mx::eval(cos, sin);
    const float * c = cos.data<float>();
    const float * s = sin.data<float>();
    // Row 1 (position 1). Layout: emb = cat(freqs, freqs). freqs[64:256] are zero ->
    // cos indices [64,256) and [320,512) == 1, sin == 0.
    int row = 1 * hd;
    for (int i = 64; i < 256; ++i) {
        XCTAssertLessThanOrEqual(std::fabs(c[row + i] - 1.0f), 1e-5f, @"cos tail %d", i);
        XCTAssertLessThanOrEqual(std::fabs(s[row + i]), 1e-5f, @"sin tail %d", i);
    }
    // The first rotated frequency at a nonzero position must actually rotate (sin != 0).
    XCTAssertGreaterThan(std::fabs(s[row + 0]), 1e-3f);
}

// --- Quantized .apml bundle export -----------------------------------------
// Synthesizes a tiny HF-style model snapshot, runs exportQuantizedBundle, and
// verifies the package: quantized projections become (weight u32 + scales +
// biases), the embedding is quantized at embed_bits, norms stay bf16, aux files
// are copied, and the manifest is self-describing. Tiny tensors -> runs fast.
- (void)testExportQuantizedBundle {
    @autoreleasepool {
        NSFileManager * fm = [NSFileManager defaultManager];
        NSString * base = [NSTemporaryDirectory() stringByAppendingPathComponent:
                           [@"apml-test-" stringByAppendingString:[[NSUUID UUID] UUIDString]]];
        NSString * modelDir = [base stringByAppendingPathComponent:@"model"];
        [fm createDirectoryAtPath:modelDir withIntermediateDirectories:YES attributes:nil error:nil];

        const int hidden = 128, vocab = 256;  // last dims divisible by group_size 64
        auto bf16 = [](const mx::Shape & shape) {
            return mx::astype(mx::random::normal(shape, mx::float32), mx::bfloat16);
        };
        const std::string P = "model.language_model.";
        std::unordered_map<std::string, mx::array> w = {
            {P + "embed_tokens.weight",                          bf16({vocab, hidden})},   // -> q (embed_bits)
            {P + "norm.weight",                                  bf16({hidden})},           // -> bf16
            {P + "layers.0.self_attn.q_proj.weight",             bf16({hidden, hidden})},   // -> q (bits)
            {P + "layers.0.mlp.gate_proj.weight",                bf16({hidden, hidden})},   // -> q (bits)
            {P + "layers.0.input_layernorm.weight",              bf16({hidden})},           // -> bf16
        };
        mx::save_safetensors([[modelDir stringByAppendingPathComponent:@"model.safetensors"] UTF8String], w);

        // Minimal aux files (exporter reads model_type and copies these verbatim).
        [@"{\"model_type\":\"gemma4\"}" writeToFile:[modelDir stringByAppendingPathComponent:@"config.json"]
                                         atomically:YES encoding:NSUTF8StringEncoding error:nil];
        [@"{\"version\":\"1.0\"}" writeToFile:[modelDir stringByAppendingPathComponent:@"tokenizer.json"]
                                   atomically:YES encoding:NSUTF8StringEncoding error:nil];

        NSString * outPath = [base stringByAppendingPathComponent:@"Tiny-Q4.apml"];
        es::ESBundleExportOptions opts;  // bits=4, group_size=64, embed_bits=8, variant "mlx-q4"
        std::string err;
        bool ok = es::exportQuantizedBundle([modelDir UTF8String], [outPath UTF8String], opts, &err);
        XCTAssertTrue(ok, @"export failed: %s", err.c_str());

        BOOL isDir = NO;
        XCTAssertTrue([fm fileExistsAtPath:outPath isDirectory:&isDir] && isDir, @"package missing");
        XCTAssertTrue([fm fileExistsAtPath:[outPath stringByAppendingPathComponent:@"tokenizer.json"]],
                      @"tokenizer.json not copied");

        // Manifest is self-describing.
        NSData * md = [NSData dataWithContentsOfFile:[outPath stringByAppendingPathComponent:@"manifest.json"]];
        NSDictionary * manifest = [NSJSONSerialization JSONObjectWithData:md options:0 error:nil];
        XCTAssertEqualObjects(manifest[@"kind"], @"apertura-model");
        XCTAssertEqualObjects(manifest[@"default_variant"], @"mlx-q4");
        XCTAssertEqualObjects(manifest[@"architecture"], @"gemma4");

        // Weights: quantized projections -> {u32 weight, scales, biases}; norms stay bf16.
        std::string st = [[outPath stringByAppendingPathComponent:@"weights/mlx-q4/model.safetensors"] UTF8String];
        auto loaded = mx::load_safetensors(st);
        auto & m = loaded.first;
        XCTAssertEqual(m.count("layers.0.self_attn.q_proj.weight"), 1u);
        XCTAssertEqual(m.count("layers.0.self_attn.q_proj.weight.scales"), 1u);
        XCTAssertEqual(m.count("layers.0.self_attn.q_proj.weight.biases"), 1u);
        XCTAssertTrue(m.at("layers.0.self_attn.q_proj.weight").dtype() == mx::uint32, @"packed weight must be u32");
        XCTAssertEqual(m.count("embed_tokens.weight.scales"), 1u, @"embedding should be quantized");
        XCTAssertEqual(m.count("norm.weight"), 1u);
        XCTAssertEqual(m.count("norm.weight.scales"), 0u, @"norm must stay bf16");
        XCTAssertTrue(m.at("norm.weight").dtype() == mx::bfloat16, @"norm must stay bf16");

        [fm removeItemAtPath:base error:nil];
    }
}

// --- Round-trip: reload-from-.apml == in-memory-quantize -------------------
// The acceptance bar for the bundle. Export a weight, reload it through the
// bundle-mode loader + factory, and assert the forward output is bit-identical
// to the path that quantizes the same bf16 weight in memory at load. (The full
// 31B argmax-stable conformance runs via the AperturaResearch driver; this is
// the same invariant on tiny tensors, runnable per-build.)
- (void)testReloadMatchesInMemoryQuant {
    @autoreleasepool {
        NSFileManager * fm = [NSFileManager defaultManager];
        NSString * baseRT = [NSTemporaryDirectory() stringByAppendingPathComponent:
                             [@"apml-rt-" stringByAppendingString:[[NSUUID UUID] UUIDString]]];
        NSString * modelDir = [baseRT stringByAppendingPathComponent:@"model"];
        [fm createDirectoryAtPath:modelDir withIntermediateDirectories:YES attributes:nil error:nil];

        const int hidden = 128, vocab = 256;
        auto bf16 = [](const mx::Shape & s) { return mx::astype(mx::random::normal(s, mx::float32), mx::bfloat16); };
        mx::array Wq = bf16({hidden, hidden});  // a q_proj
        mx::array E  = bf16({vocab, hidden});   // the embedding
        mx::array x  = bf16({4, hidden});
        mx::array h  = bf16({3, hidden});

        const std::string P = "model.language_model.";
        std::unordered_map<std::string, mx::array> w = {
            {P + "embed_tokens.weight",              E},
            {P + "layers.0.self_attn.q_proj.weight", Wq},
        };
        mx::save_safetensors([[modelDir stringByAppendingPathComponent:@"model.safetensors"] UTF8String], w);
        [@"{\"model_type\":\"gemma4\"}" writeToFile:[modelDir stringByAppendingPathComponent:@"config.json"]
                                         atomically:YES encoding:NSUTF8StringEncoding error:nil];

        NSString * apml = [baseRT stringByAppendingPathComponent:@"rt.apml"];
        es::ESBundleExportOptions opts;  // bits 4, group_size 64, embed_bits 8
        std::string err;
        XCTAssertTrue(es::exportQuantizedBundle([modelDir UTF8String], [apml UTF8String], opts, &err),
                      @"export failed: %s", err.c_str());

        // In-memory-quantize path (what load does today).
        ESLinear    linMem(Wq, opts.bits, opts.groupSize);
        ESEmbedding embMem(E, opts.embedBits, opts.groupSize);

        // Reload-from-bundle path.
        es::ESModelConfig cfg;
        es::ESWeightLoader loader([apml UTF8String], cfg);
        XCTAssertTrue(loader.isBundle(), @"loader should be in bundle mode");
        ESLinear    linDisk = es::esMakeLinear(loader, "layers.0.self_attn.q_proj.weight", 0, 0);
        ESEmbedding embDisk = es::esMakeEmbedding(loader, "embed_tokens.weight", 0, 0);

        // Same mx::quantize inputs in both paths -> identical packed weights -> identical forward.
        XCTAssertEqual(maxAbsDiff(linMem.forward(x), linDisk.forward(x)), 0.0f, @"q_proj reload != in-memory");
        XCTAssertEqual(maxAbsDiff(embMem.logits(h), embDisk.logits(h)), 0.0f, @"embed reload != in-memory");

        [fm removeItemAtPath:baseRT error:nil];
    }
}

// QAT lattice-exact export (int4 g32, learned step). Synthesize weights the way Google's
// *-qat-q4_0-unquantized checkpoints are laid out (per 32-block: w = bf16(k*d), k in [-8,7], d a
// bf16 step of either sign that is NOT tied to the block absmax -- the extreme code present varies
// per block), then assert:
//   1. quantizeQ4Lattice reports a perfect fit and mx::dequantize reproduces every bf16 weight
//      bit-for-bit (this also pins the nibble packing order against MLX's own kernels);
//   2. mx::quantize at the same g32/Q4 does NOT (the min/max affine recipe is off the lattice) --
//      the reason this path exists;
//   3. an --export-lattice bundle reloads to the exact weights through the normal factories.
- (void)testQ4LatticeExactRoundTrip {
    @autoreleasepool {
        const int rows = 96, in = 256, blocks = in / 32;
        // Steps: positive bf16 values (the QAT convention: positive step, codes [-8, 7]; a negative
        // step would put a code at +8, which the int4 range cannot hold), spread over ~3 octaves.
        mx::array d = mx::add(mx::abs(mx::multiply(mx::random::normal({rows, blocks, 1}, mx::float32), mx::array(0.01f))),
                              mx::array(0.002f));
        d = mx::astype(mx::astype(d, mx::bfloat16), mx::float32);
        // Codes: uniform in [-8, 7] -- most blocks hit both extremes, some neither; additionally
        // clamp every 3rd block to [-5, 4] and every 7th to [-3, 3] so the step must be recovered
        // from the structure, not from the absmax.
        mx::array k = mx::astype(mx::random::randint(-8, 8, {rows, blocks, 32}), mx::float32);
        mx::array bidx = mx::reshape(mx::arange(blocks), {1, blocks, 1});
        mx::array k5 = mx::clip(k, mx::array(-5.0f), mx::array(4.0f));
        mx::array k3 = mx::clip(k, mx::array(-3.0f), mx::array(3.0f));
        k = mx::where(mx::equal(mx::remainder(bidx, mx::array(3)), mx::array(0)), k5, k);
        k = mx::where(mx::equal(mx::remainder(bidx, mx::array(7)), mx::array(0)), k3, k);
        mx::array W = mx::astype(mx::reshape(mx::multiply(k, d), {rows, in}), mx::bfloat16);
        mx::eval(W);

        // 1. Lattice-exact round trip.
        es::ESLatticeFit fit;
        std::vector<mx::array> parts = es::quantizeQ4Lattice(W, &fit);
        XCTAssertEqual(fit.total, (uint64_t) rows * in);
        XCTAssertEqual(fit.exact, fit.total, @"every lattice weight must round-trip to its bf16 bits");
        // maxAbsErr is k*d (f32) vs the stored bf16 value, i.e. the checkpoint's own bf16 rounding
        // of the lattice point -- bounded by half a bf16 ulp of the largest weight, never zero.
        mx::array wMax = mx::max(mx::abs(mx::astype(W, mx::float32))); mx::eval(wMax);
        XCTAssertLessThanOrEqual(fit.maxAbsErr, wMax.item<float>() / 256.0f);
        XCTAssertEqual(parts[0].dtype(), mx::uint32);
        XCTAssertEqual(parts[0].shape(1), in / 8);
        XCTAssertEqual(parts[1].shape(1), blocks);
        mx::array back = mx::dequantize(parts[0], parts[1], parts[2], 32, 4);
        mx::array same = mx::all(mx::equal(mx::astype(back, mx::bfloat16), W));
        mx::eval(same);
        XCTAssertTrue(same.item<bool>(), @"mx::dequantize must reproduce the lattice exactly (packing order)");

        // 2. The affine min/max recipe at the same width is lossy on the same tensor.
        std::vector<mx::array> aff = mx::quantize(W, 32, 4);
        mx::array backAff = mx::dequantize(aff[0], aff[1], aff[2], 32, 4);
        mx::array nDiff = mx::sum(mx::astype(mx::not_equal(mx::astype(backAff, mx::bfloat16), W), mx::int32));
        mx::eval(nDiff);
        XCTAssertGreaterThan(nDiff.item<int32_t>(), 0, @"min/max affine g32 should miss the lattice somewhere");

        // 3. Full export in lattice mode reloads exact through esMakeLinear / esMakeEmbedding.
        NSFileManager * fm = [NSFileManager defaultManager];
        NSString * base = [NSTemporaryDirectory() stringByAppendingPathComponent:
                           [@"apml-lat-" stringByAppendingString:[[NSUUID UUID] UUIDString]]];
        NSString * modelDir = [base stringByAppendingPathComponent:@"model"];
        [fm createDirectoryAtPath:modelDir withIntermediateDirectories:YES attributes:nil error:nil];
        const std::string P = "model.language_model.";
        std::unordered_map<std::string, mx::array> w = {
            {P + "embed_tokens.weight",              W},   // on the lattice -> stored exact at Q4
            {P + "layers.0.self_attn.q_proj.weight", W},
        };
        mx::save_safetensors([[modelDir stringByAppendingPathComponent:@"model.safetensors"] UTF8String], w);
        [@"{\"model_type\":\"gemma4\"}" writeToFile:[modelDir stringByAppendingPathComponent:@"config.json"]
                                         atomically:YES encoding:NSUTF8StringEncoding error:nil];
        NSString * apml = [base stringByAppendingPathComponent:@"lat.apml"];
        es::ESBundleExportOptions opts; opts.lattice = true;  // embedBits 8 requested; grid wins
        std::string err;
        XCTAssertTrue(es::exportQuantizedBundle([modelDir UTF8String], [apml UTF8String], opts, &err),
                      @"export failed: %s", err.c_str());

        es::ESModelConfig cfg;
        es::ESWeightLoader loader([apml UTF8String], cfg);
        XCTAssertEqual(loader.bundleBits(), 4);
        XCTAssertEqual(loader.bundleGroupSize(), 32);
        XCTAssertEqual(loader.bundleEmbedBits(), 4, @"on-lattice embedding is written exact at 4 bits");
        for (const char * name : {"layers.0.self_attn.q_proj.weight", "embed_tokens.weight"}) {
            auto q = loader.quantized(name);
            mx::array rb = mx::dequantize(q.weight, q.scales, q.biases, 32, 4);
            mx::array ok = mx::all(mx::equal(mx::astype(rb, mx::bfloat16), W));
            mx::eval(ok);
            XCTAssertTrue(ok.item<bool>(), @"%s reload != QAT weights", name);
        }
        // A lattice bundle's exact head is never re-quantized, whatever width the caller asks for.
        XCTAssertTrue(loader.bundleLattice());
        ESEmbedding emb8 = es::esMakeEmbedding(loader, "embed_tokens.weight", 8, 32);
        ESEmbedding emb6 = es::esMakeEmbedding(loader, "embed_tokens.weight", 6, 32);
        ESEmbedding emb0 = es::esMakeEmbedding(loader, "embed_tokens.weight", 0, 0);
        mx::array hh = mx::astype(mx::random::normal({3, in}, mx::float32), mx::bfloat16);
        XCTAssertEqual(maxAbsDiff(emb8.logits(hh), emb0.logits(hh)), 0.0f, @"headBits 8 must keep the exact Q4 head");
        XCTAssertEqual(maxAbsDiff(emb6.logits(hh), emb0.logits(hh)), 0.0f, @"headBits 6 must keep the exact Q4 head");

        // The factories adopt the triple verbatim: the Q4 linear must equal a bf16 linear on the
        // SAME (dequantized) weights up to accumulation order — compare against the exact weights.
        ESLinear linDisk = es::esMakeLinear(loader, "layers.0.self_attn.q_proj.weight", 0, 0);
        ESLinear linRef(W, 0, 0);
        mx::array x = mx::astype(mx::random::normal({4, in}, mx::float32), mx::bfloat16);
        XCTAssertLessThan(maxAbsDiff(linDisk.forward(x), linRef.forward(x)), 0.05f,
                          @"lattice Q4 matmul should match bf16 on identical weights to accumulation noise");
        [fm removeItemAtPath:base error:nil];
    }
}

- (void)testSamplerPerInstanceSeedReproducibility {
    // Non-greedy sampling with equal seeds must produce identical draws across separate instances
    // (regression test for the old global static RNG state).
    std::vector<float> lv(64, 0.0f);
    for (int i = 0; i < 64; ++i) lv[i] = 0.1f * (float) (i % 7);
    mx::array logits(lv.data(), {64}, mx::float32);

    es::ESSamplingConfig c1; c1.greedy = false; c1.temperature = 1.0f; c1.topK = 32; c1.topP = 0.95f; c1.seed = 42;
    es::ESSamplingConfig c2 = c1;
    es::ESSamplingConfig c3 = c1; c3.seed = 9999;

    es::ESSampler s1(c1), s2(c2), s3(c3);
    std::vector<int> d1, d2, d3;
    for (int i = 0; i < 16; ++i) {
        d1.push_back(s1.sample(logits));
        d2.push_back(s2.sample(logits));
        d3.push_back(s3.sample(logits));
    }
    XCTAssertEqual(d1, d2, @"samplers with identical seeds must draw identical sequences");
    XCTAssertNotEqual(d1, d3, @"samplers with distinct seeds should diverge");
}

- (void)testDecodeAttnWithMemoryMatchesOpsReference {
    // Gemma-4 31B global layer geometry: 4 KV heads, 32 Q heads (8:1 GQA), headDim 512, 0.25 p-RoPE.
    const int numKV = 4, numQ = 32, hd = 512, L = 37, pitch = 64, M = 29, numStones = 3;
    const float eps = 1e-6f;

    mx::random::seed(1234);
    // Realistic q magnitude (~0.15 std -> dot products in ~[-12, 12], matching real QK-normed heads).
    mx::array q    = mx::astype(mx::multiply(mx::random::normal({numQ, hd}, mx::float32), mx::array(0.15f)),
                                mx::bfloat16);
    mx::array raw  = mx::astype(mx::random::normal({numKV, pitch, hd}, mx::float32), mx::bfloat16);
    mx::array mraw = mx::astype(mx::random::normal({numKV, M, hd}, mx::float32), mx::bfloat16);
    mx::array kw   = mx::astype(mx::add(mx::array(1.0f),
                                        mx::multiply(mx::random::normal({hd}, mx::float32), mx::array(0.1f))),
                                mx::bfloat16);
    mx::eval(q, raw, mraw, kw);

    // 3 stones: stone 0 (NoPE, beta=0), stone 1 (virtual pos 100..109, beta=-1.5), stone 2 (NoPE, beta=-4.0)
    std::vector<int32_t> posV(M), stoneV(M);
    std::vector<float>   betaV(M);
    for (int i = 0; i < M; ++i) {
        if (i < 10)      { stoneV[i] = 0; posV[i] = -1;        betaV[i] = 0.0f;  }
        else if (i < 20) { stoneV[i] = 1; posV[i] = 100 + i;   betaV[i] = -1.5f; }
        else             { stoneV[i] = 2; posV[i] = -1;        betaV[i] = -4.0f; }
    }
    mx::array mpos(posV.data(), {M}, mx::int32);
    mx::array mbeta(betaV.data(), {M}, mx::float32);
    mx::array mstone(stoneV.data(), {M}, mx::int32);

    es::ESRotaryEmbedding rot(hd, 1000000.0f, 0.25f, mx::bfloat16);
    const std::vector<float> & invF = rot.invFreq();

    // 1. Run fused bf16 live + memory kernel.
    auto res = es::esDecodeAttnGlobalWithMemory(q, raw, L, pitch, mraw, mpos, mbeta, mstone,
                                                numStones, kw, eps, invF);
    mx::eval(res.out, res.stoneMass, res.liveMass);

    // 2. Independent ops reference (exact f32 softmax over [mem, live]).
    auto reconstruct = [&](const mx::array & buf, const std::vector<int32_t> & pvec) {
        const int n = (int) pvec.size();
        es::ESRMSNorm kn(kw, eps, false), vn(eps, false);
        mx::array K = kn.forward(buf);
        mx::array V = vn.forward(buf);
        std::vector<float> pf(n);
        for (int i = 0; i < n; ++i) pf[i] = pvec[i] < 0 ? 0.0f : (float) pvec[i];
        mx::array freqs = mx::matmul(mx::array(pf.data(), {n, 1}, mx::float32),
                                     mx::array(invF.data(), {1, hd / 2}, mx::float32));
        mx::array emb = mx::concatenate({freqs, freqs}, -1);
        mx::array isNoPE = mx::reshape(mx::less(mx::array(pvec.data(), {n}, mx::int32), mx::array(0, mx::int32)),
                                       {n, 1});
        mx::array c = mx::expand_dims(mx::astype(mx::where(isNoPE, mx::array(1.0f), mx::cos(emb)), mx::bfloat16), 0);
        mx::array s = mx::expand_dims(mx::astype(mx::where(isNoPE, mx::array(0.0f), mx::sin(emb)), mx::bfloat16), 0);
        K = mx::add(mx::multiply(K, c), mx::multiply(es::rotateHalf(K), s));
        return std::make_pair(K, V);
    };
    std::vector<int32_t> livePos(L);
    for (int i = 0; i < L; ++i) livePos[i] = i;
    auto liveKV = reconstruct(mx::slice(raw, {0, 0, 0}, {numKV, L, hd}), livePos);
    auto memKV  = reconstruct(mraw, posV);
    mx::array Kall = es::repeatKV(mx::concatenate({memKV.first, liveKV.first}, 1), 8);   // [32, M+L, 512]
    mx::array Vall = es::repeatKV(mx::concatenate({memKV.second, liveKV.second}, 1), 8);
    mx::array q3 = mx::reshape(mx::astype(q, mx::float32), {numQ, 1, hd});
    mx::array scores = mx::squeeze(mx::matmul(q3, mx::swapaxes(mx::astype(Kall, mx::float32), -1, -2)), 1); // [32, M+L]
    std::vector<float> fullBias(M + L, 0.0f);
    for (int i = 0; i < M; ++i) fullBias[i] = betaV[i];
    scores = mx::add(scores, mx::reshape(mx::array(fullBias.data(), {M + L}, mx::float32), {1, M + L}));
    mx::array probs = mx::softmax(scores, -1, /*precise=*/true);  // [32, M+L] f32
    mx::array refOut = mx::squeeze(mx::matmul(mx::expand_dims(probs, 1), mx::astype(Vall, mx::float32)), 1);
    mx::eval(probs, refOut);

    XCTAssertLessThan(maxAbsDiff(res.out, refOut), 2.5e-2f,
                      @"fused decode+memory kernel must match ops reference to bf16 floor");

    // Verify per-stone + live attention mass normalization and exactness.
    const float * sm = res.stoneMass.data<float>();
    const float * lm = res.liveMass.data<float>();
    const float * pp = probs.data<float>();
    for (int h = 0; h < numQ; ++h) {
        float sumMass = lm[h];
        float refStone[3] = {0, 0, 0};
        for (int i = 0; i < M; ++i) refStone[stoneV[i]] += pp[h * (M + L) + i];
        float refLive = 0.0f;
        for (int i = 0; i < L; ++i) refLive += pp[h * (M + L) + M + i];
        for (int k = 0; k < numStones; ++k) {
            sumMass += sm[h * numStones + k];
            XCTAssertLessThan(std::fabs(sm[h * numStones + k] - refStone[k]), 5e-3f,
                              @"stone %d mass mismatch on head %d", k, h);
        }
        XCTAssertLessThan(std::fabs(lm[h] - refLive), 5e-3f, @"live mass mismatch on head %d", h);
        XCTAssertLessThan(std::fabs(sumMass - 1.0f), 1e-4f, @"total mass must sum to 1 on head %d", h);
    }

    // 3. Strongly negative beta (-100) must suppress memory completely and match plain esDecodeAttnGlobal.
    std::vector<float> deadBeta(M, -100.0f);
    mx::array mbetaDead(deadBeta.data(), {M}, mx::float32);
    auto resDead = es::esDecodeAttnGlobalWithMemory(q, raw, L, pitch, mraw, mpos, mbetaDead, mstone,
                                                    numStones, kw, eps, invF);
    mx::array plain = es::esDecodeAttnGlobal(q, raw, L, pitch, kw, eps, invF);
    mx::eval(resDead.out, resDead.liveMass, plain);
    XCTAssertLessThan(maxAbsDiff(resDead.out, plain), 1e-2f,
                      @"fully suppressed memory (beta=-100) must match no-memory decode kernel");
    XCTAssertGreaterThan(resDead.liveMass.data<float>()[0], 0.9999f);

    // 4. Q8 live cache + memory kernel must match the dequantized-Q8 ops reference to bf16 floor.
    auto qsb = es::ESKVCache::quantizeRawRows(raw);
    mx::eval(qsb[0], qsb[1], qsb[2]);
    mx::array rawDeq = mx::astype(
        mx::add(mx::multiply(mx::astype(qsb[0], mx::float32), qsb[1]), qsb[2]), mx::bfloat16);
    auto liveQ8KV = reconstruct(mx::slice(rawDeq, {0, 0, 0}, {numKV, L, hd}), livePos);
    mx::array KallQ8 = es::repeatKV(mx::concatenate({memKV.first, liveQ8KV.first}, 1), 8);
    mx::array VallQ8 = es::repeatKV(mx::concatenate({memKV.second, liveQ8KV.second}, 1), 8);
    mx::array scQ8 = mx::squeeze(mx::matmul(q3, mx::swapaxes(mx::astype(KallQ8, mx::float32), -1, -2)), 1);
    scQ8 = mx::add(scQ8, mx::reshape(mx::array(fullBias.data(), {M + L}, mx::float32), {1, M + L}));
    mx::array prQ8 = mx::softmax(scQ8, -1, /*precise=*/true);
    mx::array refQ8Out = mx::squeeze(mx::matmul(mx::expand_dims(prQ8, 1), mx::astype(VallQ8, mx::float32)), 1);

    auto resQ8 = es::esDecodeAttnGlobalQ8WithMemory(q, qsb[0], qsb[1], qsb[2], L, pitch,
                                                    mraw, mpos, mbeta, mstone, numStones, kw, eps, invF);
    mx::eval(resQ8.out, resQ8.stoneMass, resQ8.liveMass, refQ8Out);
    XCTAssertLessThan(maxAbsDiff(resQ8.out, refQ8Out), 2.5e-2f,
                      @"Q8 live + memory kernel must match dequantized-Q8 ops reference to bf16 floor");
    float sumQ8 = resQ8.liveMass.data<float>()[0];
    for (int k = 0; k < numStones; ++k) sumQ8 += resQ8.stoneMass.data<float>()[k];
    XCTAssertLessThan(std::fabs(sumQ8 - 1.0f), 1e-4f);
}

- (void)testMemoryBankBedrockSplitPersistenceAndTelemetry {
    @autoreleasepool {
        es::ESMemoryBank bank;
        mx::array tA = mx::astype(mx::random::normal({4, 6, 512}, mx::float32), mx::bfloat16);
        mx::array tB = mx::astype(mx::random::normal({4, 8, 512}, mx::float32), mx::bfloat16);
        mx::eval(tA, tB);

        es::ESMemoryStone sA; sA.id = "vow"; sA.title = "Core Vow"; sA.pinned = true;  sA.beta = 0.0f;  sA.numTokens = 6; sA.encodedOffset = 100; sA.kRawByLayer.emplace(5, tA);
        es::ESMemoryStone sB; sB.id = "pal"; sB.title = "Palimpsest"; sB.pinned = false; sB.beta = -2.0f; sB.numTokens = 8; sB.encodedOffset = 100; sB.kRawByLayer.emplace(5, tB);
        bank.addStone(sA);
        bank.addStone(sB);

        // Bedrock split: only pinned stones active by default; unpinned silent until summoned.
        XCTAssertTrue(bank.hasActiveMemory());
        XCTAssertEqual(bank.activeStoneCount(), 1);
        XCTAssertEqual(bank.activeTokenCount(), 6);
        XCTAssertTrue(bank.summon("pal"));
        XCTAssertEqual(bank.activeStoneCount(), 2);
        XCTAssertEqual(bank.activeTokenCount(), 14);
        bank.clearSummoned();
        XCTAssertEqual(bank.activeStoneCount(), 1);

        // Atomic safetensors round-trip.
        NSString * tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:
                          [NSString stringWithFormat:@"apertura-membank-%@.safetensors", [[NSUUID UUID] UUIDString]]];
        std::string err;
        XCTAssertTrue(bank.save([tmp UTF8String], &err), @"save failed: %s", err.c_str());
        es::ESMemoryBank loaded = es::ESMemoryBank::load([tmp UTF8String]);
        XCTAssertEqual(loaded.stones().size(), (size_t) 2);
        XCTAssertEqual(loaded.activeStoneCount(), 1);
        XCTAssertNotEqual(loaded.findStone("pal"), nullptr);
        XCTAssertEqualWithAccuracy(loaded.findStone("pal")->beta, -2.0f, 1e-6f);
        XCTAssertEqual(maxAbsDiff(loaded.findStone("vow")->kRawByLayer.at(5), tA), 0.0f);

        // Lazy telemetry accumulation & snapshot.
        float smV[1] = {0.25f};
        loaded.recordLayerMassLazy(5, mx::array(smV, {1}, mx::float32), mx::array(0.75f, mx::float32));
        auto tel = loaded.telemetrySnapshot();
        XCTAssertEqual(tel.byLayer.size(), (size_t) 1);
        XCTAssertEqual(tel.byLayer[0].steps, 1);
        XCTAssertEqualWithAccuracy(tel.byLayer[0].stoneMassSum[0], 0.25f, 1e-5f);
        XCTAssertEqualWithAccuracy(tel.byLayer[0].liveMassSum, 0.75f, 1e-5f);

        [[NSFileManager defaultManager] removeItemAtPath:tmp error:nil];
    }
}

- (void)testBundleManifestValidationAndSourceNormalization {
    @autoreleasepool {
        NSFileManager * fm = [NSFileManager defaultManager];
        NSString * base = [NSTemporaryDirectory() stringByAppendingPathComponent:
                           [@"apml-val-" stringByAppendingString:[[NSUUID UUID] UUIDString]]];
        NSString * modelDir = [base stringByAppendingPathComponent:@"src"];
        [fm createDirectoryAtPath:modelDir withIntermediateDirectories:YES attributes:nil error:nil];

        mx::array W = mx::random::normal({64, 64}, mx::bfloat16);
        mx::eval(W);
        const std::string P = "model.language_model.";
        std::unordered_map<std::string, mx::array> w = {
            {P + "embed_tokens.weight", W},
            {P + "layers.0.self_attn.q_proj.weight", W},
        };
        mx::save_safetensors([[modelDir stringByAppendingPathComponent:@"model.safetensors"] UTF8String], w);
        [@"{\"model_type\":\"gemma4\"}" writeToFile:[modelDir stringByAppendingPathComponent:@"config.json"]
                                         atomically:YES encoding:NSUTF8StringEncoding error:nil];

        // 1. HF cache path provenance normalization + zero leftover sibling temp dirs.
        NSString * apml = [base stringByAppendingPathComponent:@"out.apml"];
        es::ESBundleExportOptions opts;
        opts.bits = 4; opts.groupSize = 32; opts.embedBits = 8;
        opts.sourceModelId = "/Users/alice/.cache/huggingface/hub/"
                             "models--google--gemma-4-31B-it-qat-q4_0-unquantized/"
                             "snapshots/deadbeef1234";
        std::string err;
        XCTAssertTrue(es::exportQuantizedBundle([modelDir UTF8String], [apml UTF8String], opts, &err),
                      @"export failed: %s", err.c_str());

        NSString * mPath = [apml stringByAppendingPathComponent:@"manifest.json"];
        NSDictionary * manifest = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:mPath]
                                                                  options:0 error:nil];
        XCTAssertEqualObjects(manifest[@"source"][@"model_id"], @"google/gemma-4-31B-it-qat-q4_0-unquantized");
        XCTAssertEqualObjects(manifest[@"source"][@"revision"], @"deadbeef1234");
        for (NSString * item in [fm contentsOfDirectoryAtPath:base error:nil]) {
            XCTAssertFalse([item hasPrefix:@".apml-tmp-"], @"leftover staging dir: %@", item);
        }

        // 2. Plain local path strips home/directory prefix (no username leak).
        NSString * apmlLocal = [base stringByAppendingPathComponent:@"local.apml"];
        opts.sourceModelId = "/Users/alice/Models/custom-gemma/";
        opts.sourceRevision = "";
        XCTAssertTrue(es::exportQuantizedBundle([modelDir UTF8String], [apmlLocal UTF8String], opts, &err),
                      @"local export failed: %s", err.c_str());
        NSDictionary * mLocal = [NSJSONSerialization JSONObjectWithData:
            [NSData dataWithContentsOfFile:[apmlLocal stringByAppendingPathComponent:@"manifest.json"]]
                                                                options:0 error:nil];
        XCTAssertEqualObjects(mLocal[@"source"][@"model_id"], @"custom-gemma");

        // 3. loadBundle contract validation rejects bad version, arch, runtime, scheme, and path traversal.
        auto writeManifest = [&](NSDictionary * m) {
            NSData * d = [NSJSONSerialization dataWithJSONObject:m options:0 error:nil];
            [d writeToFile:mPath atomically:YES];
        };
        auto assertLoadThrows = [&](NSString * label) {
            es::ESModelConfig cfg;
            bool threw = false;
            try { es::ESWeightLoader loader([apml UTF8String], cfg); }
            catch (const std::exception &) { threw = true; }
            XCTAssertTrue(threw, @"loadBundle should reject %@", label);
        };

        NSMutableDictionary * bad = [manifest mutableCopy];
        bad[@"format_version"] = @2;
        writeManifest(bad);
        assertLoadThrows(@"format_version=2");

        bad = [manifest mutableCopy];
        bad[@"architecture"] = @"llama";
        writeManifest(bad);
        assertLoadThrows(@"architecture=llama");

        bad = [manifest mutableCopy];
        NSMutableDictionary * v = [manifest[@"variants"][0] mutableCopy];
        v[@"runtime"] = @"coreai";
        bad[@"variants"] = @[ v ];
        writeManifest(bad);
        assertLoadThrows(@"runtime=coreai");

        bad = [manifest mutableCopy];
        v = [manifest[@"variants"][0] mutableCopy];
        NSMutableDictionary * q = [v[@"quantization"] mutableCopy];
        q[@"scheme"] = @"gguf-q4k";
        v[@"quantization"] = q;
        bad[@"variants"] = @[ v ];
        writeManifest(bad);
        assertLoadThrows(@"scheme=gguf-q4k");

        bad = [manifest mutableCopy];
        v = [manifest[@"variants"][0] mutableCopy];
        v[@"path"] = @"../escape";
        bad[@"variants"] = @[ v ];
        writeManifest(bad);
        assertLoadThrows(@"unsafe variant path");

        // Restoring valid manifest reloads cleanly.
        writeManifest(manifest);
        es::ESModelConfig cfg;
        XCTAssertNoThrow(es::ESWeightLoader([apml UTF8String], cfg));

        [fm removeItemAtPath:base error:nil];
    }
}

- (void)testBundleV11ShardingVisionFingerprintsAndMixedPrecision {
    @autoreleasepool {
        NSFileManager * fm = [NSFileManager defaultManager];
        NSString * base = [NSTemporaryDirectory() stringByAppendingPathComponent:
                           [@"apml-v11-" stringByAppendingString:[[NSUUID UUID] UUIDString]]];
        NSString * srcDir = [base stringByAppendingPathComponent:@"src"];
        [fm createDirectoryAtPath:srcDir withIntermediateDirectories:YES attributes:nil error:nil];

        mx::array W0 = mx::random::normal({64, 64}, mx::bfloat16);
        mx::array W1 = mx::random::normal({64, 64}, mx::bfloat16);
        mx::array E  = mx::random::normal({64, 64}, mx::bfloat16);
        mx::array Vp = mx::random::normal({64, 64}, mx::bfloat16);
        mx::array Ve = mx::random::normal({64, 64}, mx::bfloat16);
        mx::array x  = mx::random::normal({2, 64}, mx::bfloat16);
        mx::eval(W0, W1, E, Vp, Ve, x);

        std::unordered_map<std::string, mx::array> w = {
            {"model.language_model.embed_tokens.weight",              E},
            {"model.language_model.layers.0.self_attn.q_proj.weight", W0}, // sliding (Q4)
            {"model.language_model.layers.1.self_attn.q_proj.weight", W1}, // global  (Q8 override)
            {"model.vision_tower.patch_embedder.input_proj.weight",   Vp},
            {"model.embed_vision.embedding_projection.weight",        Ve},
        };
        mx::save_safetensors([[srcDir stringByAppendingPathComponent:@"model.safetensors"] UTF8String], w);
        // Minimal Gemma-4 config with layer 0 sliding, layer 1 full_attention, plus vision_config.
        NSString * cfgJson =
            @"{\"model_type\":\"gemma4\","
             @"\"text_config\":{\"hidden_size\":64,\"num_hidden_layers\":2,\"num_attention_heads\":2,"
             @"\"num_key_value_heads\":2,\"head_dim\":32,\"global_head_dim\":32,\"intermediate_size\":128,"
             @"\"vocab_size\":64,\"layer_types\":[\"sliding_attention\",\"full_attention\"]},"
             @"\"vision_config\":{\"model_type\":\"gemma4_vision\",\"hidden_size\":64,\"num_hidden_layers\":1,"
             @"\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":32,\"intermediate_size\":128}}";
        [cfgJson writeToFile:[srcDir stringByAppendingPathComponent:@"config.json"]
                  atomically:YES encoding:NSUTF8StringEncoding error:nil];

        // 1. Export sharded text + separate vision.safetensors + mixed precision (global Q8, local Q4).
        NSString * apml = [base stringByAppendingPathComponent:@"mixed.apml"];
        es::ESBundleExportOptions opts;
        opts.bits = 4; opts.groupSize = 32; opts.embedBits = 8;
        opts.globalAttnBits = 8;
        opts.shardMaxBytes = 4096; // force multiple text-00001-of-0000N.safetensors shards
        opts.includeVision = true;
        std::string err;
        XCTAssertTrue(es::exportQuantizedBundle([srcDir UTF8String], [apml UTF8String], opts, &err),
                      @"export failed: %s", err.c_str());

        NSDictionary * manifest = [NSJSONSerialization JSONObjectWithData:
            [NSData dataWithContentsOfFile:[apml stringByAppendingPathComponent:@"manifest.json"]]
                                                                  options:0 error:nil];
        XCTAssertEqualObjects(manifest[@"name"], @"mixed");
        XCTAssertTrue([manifest[@"created"] length] >= 20);
        XCTAssertEqualObjects(manifest[@"modalities"], (@[@"text", @"vision"]));
        NSDictionary * v = manifest[@"variants"][0];
        NSArray * textFiles = v[@"files"];
        NSArray * visionFiles = v[@"vision_files"];
        XCTAssertGreaterThan(textFiles.count, 1u, @"expected sharded text files");
        XCTAssertTrue([textFiles[0] hasPrefix:@"text-00001-of-"]);
        XCTAssertEqualObjects(visionFiles, (@[@"vision.safetensors"]));
        XCTAssertEqual([(NSString *)v[@"text_fingerprint"] length], 64u);
        XCTAssertEqual([(NSString *)v[@"vision_fingerprint"] length], 64u);
        XCTAssertGreaterThan([v[@"approx_bytes"] unsignedLongLongValue], 0ULL);
        XCTAssertEqualObjects(v[@"quantization"][@"mixed_precision"], @YES);

        // Reload with vision enabled -> verify mixed-precision bit-exactness + vision present.
        es::ESModelConfig cfgVis = es::ESModelConfig::fromConfigJSON([[srcDir stringByAppendingPathComponent:@"config.json"] UTF8String]);
        es::ESWeightLoader loaderVis([apml UTF8String], cfgVis);
        XCTAssertTrue(loaderVis.hasVisionTower());
        XCTAssertEqual(loaderVis.quantSpecFor("layers.0.self_attn.q_proj.weight", 4).bits, 4);
        XCTAssertEqual(loaderVis.quantSpecFor("layers.1.self_attn.q_proj.weight", 4).bits, 8);

        es::ESLinear lin0Disk = es::esMakeLinear(loaderVis, "layers.0.self_attn.q_proj.weight", 0, 0);
        es::ESLinear lin1Disk = es::esMakeLinear(loaderVis, "layers.1.self_attn.q_proj.weight", 0, 0);
        es::ESLinear lin0Mem(W0, 4, 32);
        es::ESLinear lin1Mem(W1, 8, 32);
        XCTAssertEqual(maxAbsDiff(lin0Disk.forward(x), lin0Mem.forward(x)), 0.0f);
        XCTAssertEqual(maxAbsDiff(lin1Disk.forward(x), lin1Mem.forward(x)), 0.0f);

        // Reload with vision disabled -> vision.safetensors skipped, textFingerprint identical.
        es::ESModelConfig cfgText = cfgVis; cfgText.vision.present = false;
        es::ESWeightLoader loaderText([apml UTF8String], cfgText);
        XCTAssertFalse(loaderText.hasVisionTower());
        XCTAssertEqual(loaderText.textFingerprint(), loaderVis.textFingerprint());

        // Rename bundle -> textFingerprint stays rename-invariant.
        NSString * renamed = [base stringByAppendingPathComponent:@"renamed-bundle.apml"];
        XCTAssertTrue([fm moveItemAtPath:apml toPath:renamed error:nil]);
        es::ESWeightLoader loaderRenamed([renamed UTF8String], cfgVis);
        XCTAssertEqual(loaderRenamed.textFingerprint(), loaderVis.textFingerprint());

        // 2. Export text-only then attachVisionToBundle in place -> textFingerprint untouched!
        NSString * textOnly = [base stringByAppendingPathComponent:@"textonly.apml"];
        opts.includeVision = false;
        XCTAssertTrue(es::exportQuantizedBundle([srcDir UTF8String], [textOnly UTF8String], opts, &err),
                      @"text-only export failed: %s", err.c_str());
        es::ESWeightLoader beforeAttach([textOnly UTF8String], cfgVis);
        XCTAssertFalse(beforeAttach.hasVisionTower());
        std::string fpBefore = beforeAttach.textFingerprint();

        XCTAssertTrue(es::attachVisionToBundle([srcDir UTF8String], [textOnly UTF8String], &err),
                      @"attachVisionToBundle failed: %s", err.c_str());
        es::ESWeightLoader afterAttach([textOnly UTF8String], cfgVis);
        XCTAssertTrue(afterAttach.hasVisionTower());
        XCTAssertEqual(afterAttach.textFingerprint(), fpBefore,
                       @"attaching vision must not change textFingerprint");
        XCTAssertEqual(afterAttach.visionFingerprint().size(), (size_t)64);

        [fm removeItemAtPath:base error:nil];
    }
}

- (void)testExifOrientationAppliedInImagePreprocessor {
    @autoreleasepool {
        // Build a 96x48 landscape image whose stored top-left half is bright red and right half is blue.
        const size_t W = 96, H = 48;
        std::vector<uint8_t> rgba(W * H * 4, 0);
        for (size_t y = 0; y < H; ++y) {
            for (size_t x = 0; x < W; ++x) {
                size_t idx = (y * W + x) * 4;
                if (x < W / 2) { rgba[idx + 0] = 250; rgba[idx + 1] = 10;  rgba[idx + 2] = 10;  }
                else           { rgba[idx + 0] = 10;  rgba[idx + 1] = 10;  rgba[idx + 2] = 250; }
                rgba[idx + 3] = 255;
            }
        }
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, W * 4, cs,
                                                 (CGBitmapInfo)kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGImageRef rawImg = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);
        CGColorSpaceRelease(cs);

        // Save with EXIF orientation 6 (90 deg CW): visual image becomes 48x96 portrait with
        // red on TOP half and blue on BOTTOM half.
        NSString * jpgPath = [NSTemporaryDirectory() stringByAppendingPathComponent:
                              [NSString stringWithFormat:@"ap-exif6-%@.jpg", [[NSUUID UUID] UUIDString]]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)[NSURL fileURLWithPath:jpgPath],
            CFSTR("public.jpeg"), 1, nullptr);
        NSDictionary * props = @{ (__bridge NSString *)kCGImagePropertyOrientation : @6 };
        CGImageDestinationAddImage(dst, rawImg, (__bridge CFDictionaryRef)props);
        XCTAssertTrue(CGImageDestinationFinalize(dst));
        CFRelease(dst);
        CGImageRelease(rawImg);

        es::ESVisionConfig vcfg;
        vcfg.present = true;
        es::ESImagePreprocessor pre(vcfg);
        es::ESImagePatches out = pre.processFile([jpgPath UTF8String], 70);
        [[NSFileManager defaultManager] removeItemAtPath:jpgPath error:nil];

        // Visual orientation is portrait (height > width).
        XCTAssertGreaterThan(out.patchHeight, out.patchWidth, @"EXIF orientation 6 should produce portrait patches");
        mx::eval(out.pixelValues);
        const float * data = out.pixelValues.data<float>();
        const int pp = vcfg.patchPixels();
        // Top-most patch (row 0, col 0) should be red (R > B); bottom-most patch should be blue (B > R).
        const float topR = data[0], topB = data[2];
        const size_t botOff = (size_t)((out.patchHeight - 1) * out.patchWidth) * pp;
        const float botR = data[botOff + 0], botB = data[botOff + 2];
        XCTAssertGreaterThan(topR, topB, @"top patch should be red after 90 CW EXIF rotation");
        XCTAssertGreaterThan(botB, botR, @"bottom patch should be blue after 90 CW EXIF rotation");
    }
}

@end
