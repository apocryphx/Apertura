#!/bin/bash
# build_ios_gate_app.sh — build + sign the DeviceGate runner app (after Tools/build_ios_gate.sh).
#   sh Tools/build_ios_gate_app.sh
# Then, with <udid> from `xcrun devicectl list devices`:
#   xcrun devicectl device install app --device <udid> DeviceGate/build/dd/Build/Products/Release-iphoneos/DeviceGate.app
#   xcrun devicectl device copy to --device <udid> --domain-type appDataContainer \
#       --domain-identifier com.apocryphx.apertura.DeviceGate \
#       --source "/Volumes/Gemma 4/gemma-4-E2B-it-qat-q4.apml" --destination Documents/gemma-4-E2B-it-qat-q4.apml
#   xcrun devicectl device process launch --device <udid> --console --terminate-existing \
#       com.apocryphx.apertura.DeviceGate -- @DOCS/gemma-4-E2B-it-qat-q4.apml --swa-verify
set -eu
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
MLX="${APERTURA_IOS_MLX:-$ROOT/../mlx}"
xcodebuild -project DeviceGate/DeviceGate.xcodeproj -scheme DeviceGate -configuration Release \
    -destination 'generic/platform=iOS' -derivedDataPath DeviceGate/build/dd -allowProvisioningUpdates \
    IPHONEOS_DEPLOYMENT_TARGET=26.2 \
    "CODE_SIGN_ENTITLEMENTS=$ROOT/DeviceGate/DeviceGate.entitlements" \
    "OTHER_LDFLAGS=-L$ROOT/DeviceGate/lib -L$MLX/build-ios -laperturagate -lmlx -lc++ -licucore -framework Foundation -framework Metal -framework Accelerate -framework QuartzCore -framework MetalPerformanceShaders -framework CoreGraphics -framework ImageIO -framework UniformTypeIdentifiers" \
    build
