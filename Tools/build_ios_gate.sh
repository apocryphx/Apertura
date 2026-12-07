#!/bin/bash
# build_ios_gate.sh — compile the engine + the AperturaResearch gates for an iOS device.
#   sh Tools/build_ios_gate.sh [--mlx]     --mlx also (re)builds ../mlx/build-ios first
# Output: DeviceGate/lib/libaperturagate.a (the 62 sources the AperturaResearch target compiles,
# with main() renamed to apertura_gate_main) and DeviceGate/DeviceGate/mlx.metallib (the iOS
# metallib, picked up as an app resource so MLX finds it colocated with the executable).
# The DeviceGate app (DeviceGate/DeviceGate.xcodeproj) links the archive plus
# ../mlx/build-ios/libmlx.a and forwards its launch arguments to apertura_gate_main.
# Purpose: run the NAX-sensitive gates on an A-series phone (no NAX Mac available, 2026-12-06).
# NAX: upstream MLX's iOS build compiles NO NAX kernels (root CMakeLists sets MLX_METAL_VERSION 0
# off macOS), so with plain ../mlx the phone reports "NAX off". For a NAX run, point
# APERTURA_IOS_MLX at a worktree whose CMakeLists sets MLX_METAL_VERSION 400 and
# MACOS_SDK_VERSION for iOS (experiment: ../mlx-ios-nax), for both this script and the app script.

set -eu
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
CODE="$(cd .. && pwd)"
MLX="${APERTURA_IOS_MLX:-$CODE/mlx}"   # MLX checkout whose build-ios/ is used (see NAX note below)
OCT="$CODE/ObjCTokenizer/ObjCTokenizer"
MIN_IOS=26.2
OUT="$ROOT/DeviceGate/lib"
OBJ="$ROOT/DeviceGate/build/obj"
mkdir -p "$OUT" "$OBJ"

if [ "${1:-}" = "--mlx" ] || [ ! -f "$MLX/build-ios/libmlx.a" ]; then
    cmake -S "$MLX" -B "$MLX/build-ios" -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
          -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=$MIN_IOS \
          -DBUILD_SHARED_LIBS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF -DMLX_BUILD_TESTS=OFF \
          -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_GGUF=OFF
    cmake --build "$MLX/build-ios" --target mlx -j 12
fi

SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
COMMON=(-arch arm64 -isysroot "$SDK" -miphoneos-version-min=$MIN_IOS -O2 -fobjc-arc -fmodules
        -I"$MLX" -I"$ROOT/aptransformer" -I"$ROOT/AperturaResearch" -I"$ROOT/AperturaResearch/include"
        -I"$ROOT/AperturaKit" -I"$CODE/ObjCTokenizer" -I"$OCT" -I"$OCT/Internal" -I"$OCT/Vendor/yyjson")

# The same sources the AperturaResearch target compiles (its AperturaKit subset, not the whole kit).
KIT=(APContent.m APError.m APGenerationOptions.m APMessage.m APModel.mm APModelConfiguration.m
     APResponse.m APLocalSession.mm APSession.m ESTokenizer.mm ESChatTemplate.mm APSelectorTool.m
     APGoogleSession.m APImageTranscoding.m APCheckpointStore.mm APLocalSession+Checkpointing.mm
     APGemmaToolGrammar.m APGlyphCall.m)
SRCS=("$ROOT"/aptransformer/*.mm "${KIT[@]/#/$ROOT/AperturaKit/}"
      "$OCT"/*.m "$OCT"/Internal/*.m "$OCT"/Vendor/yyjson/yyjson.c "$ROOT"/AperturaResearch/main.mm)

compile() {  # src
    local src="$1" base o
    base="$(basename "$src")"; o="$OBJ/${base%.*}.o"
    [ "$o" -nt "$src" ] && [ -z "${FORCE:-}" ] && return 0
    case "$src" in
        */main.mm) xcrun -sdk iphoneos clang++ "${COMMON[@]}" -std=gnu++20 -Dmain=apertura_gate_main -c "$src" -o "$o" ;;
        *.mm)      xcrun -sdk iphoneos clang++ "${COMMON[@]}" -std=gnu++20 -c "$src" -o "$o" ;;
        *)         xcrun -sdk iphoneos clang   "${COMMON[@]}" -std=gnu17  -c "$src" -o "$o" ;;
    esac
}

FAIL=0; PIDS=()
for s in "${SRCS[@]}"; do
    compile "$s" & PIDS+=($!)
    if [ ${#PIDS[@]} -ge 10 ]; then for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done; PIDS=(); fi
done
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
[ $FAIL = 0 ] || { echo "error compile failed" >&2; exit 1; }

rm -f "$OUT/libaperturagate.a"
xcrun -sdk iphoneos libtool -static -o "$OUT/libaperturagate.a" "$OBJ"/*.o
cp -f "$MLX/build-ios/mlx/backend/metal/kernels/mlx.metallib" "$ROOT/DeviceGate/DeviceGate/mlx.metallib"
echo "built $OUT/libaperturagate.a ($(ls "$OBJ"/*.o | wc -l | tr -d ' ') objects) + mlx.metallib"
