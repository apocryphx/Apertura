#!/bin/sh
# build_mlx.sh — build the MLX static library the engine links against.
#   sh Tools/build_mlx.sh            clone if missing, build the checkout as it stands
#   sh Tools/build_mlx.sh --update   fast-forward ../mlx to upstream main first, then build
#   sh Tools/build_mlx.sh --status   report checkout vs last build, no mutation
# MLX is plain upstream main, no fork, no patches, no pinned commit (the pin was dropped
# 2026-11-30: its only reason, upstream failing to compile against the macOS 27 SDK, is fixed).
# The checkout lives as a sibling of this repo (../mlx). The build is machine-specific
# (libmlx.a bakes in an absolute metallib path) — rebuild per machine, never sync.
# After --update, re-run Tools/smoke.sh: MLX kernel changes shift numerics, and the gates
# (not token identity with the previous build) are what says the new build is good.

set -eu
cd "$(dirname "$0")/.."            # repo root
CODE="$(cd .. && pwd)"             # the code/ folder holding all siblings
MLX="$CODE/mlx"
STAMP="$MLX/build/.apertura-built-commit"   # the commit libmlx.a was last built from

if [ ! -d "$MLX" ]; then
    [ "${1:-}" = "--status" ] && { echo "error no checkout at $MLX" >&2; exit 1; }
    git -C "$CODE" clone https://github.com/ml-explore/mlx.git
fi

HEAD_NOW="$(git -C "$MLX" rev-parse HEAD)"
DIRTY="$(git -C "$MLX" status --porcelain --untracked-files=no)"

if [ "${1:-}" = "--status" ]; then
    BUILT="$(cat "$STAMP" 2>/dev/null || echo unknown)"
    echo "HEAD   $HEAD_NOW ($(git -C "$MLX" describe --tags --always))"
    echo "built  $BUILT"
    [ -n "$DIRTY" ] && echo "state  dirty" || echo "state  clean"
    [ "$HEAD_NOW" = "$BUILT" ] && echo "match  yes" || echo "match  no"
    exit 0
fi

if [ "${1:-}" = "--update" ]; then
    if [ -n "$DIRTY" ]; then
        echo "error ../mlx has uncommitted changes — stash or commit there first" >&2
        exit 1
    fi
    git -C "$MLX" fetch origin
    git -C "$MLX" checkout main
    git -C "$MLX" merge --ff-only origin/main
    HEAD_NOW="$(git -C "$MLX" rev-parse HEAD)"
elif [ -n "$DIRTY" ]; then
    echo "warn  ../mlx has uncommitted changes — building as-is"
fi

# A build tree configured at a different source path (checkout moved) poisons both the
# CMake cache and the absolute metallib path baked into libmlx.a — start clean.
CACHE="$MLX/build/CMakeCache.txt"
if [ -f "$CACHE" ] && [ "$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$CACHE")" != "$MLX" ]; then
    echo "warn  stale CMake cache (checkout was moved) — wiping ../mlx/build for a clean build"
    rm -rf "$MLX/build"
fi

# Deployment target: MLX defaults to the HOST macOS version (27.3 on a 27.3 machine), which makes
# every libmlx.a object "built for newer macOS than being linked" against the project's 27.0
# targets. Pin it to the project's MACOSX_DEPLOYMENT_TARGET (NAX kernels need >= 26.2).
cmake -S "$MLX" -B "$MLX/build" -DBUILD_SHARED_LIBS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF \
      -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0
cmake --build "$MLX/build" --target mlx

LIB="$MLX/build/libmlx.a"
METALLIB="$MLX/build/mlx/backend/metal/kernels/mlx.metallib"
[ -f "$LIB" ]      || { echo "error missing $LIB" >&2; exit 1; }
[ -f "$METALLIB" ] || { echo "error missing $METALLIB" >&2; exit 1; }
[ -n "$DIRTY" ] && echo "$HEAD_NOW-dirty" > "$STAMP" || echo "$HEAD_NOW" > "$STAMP"

echo "built mlx $(git -C "$MLX" describe --tags --always) -> $LIB"
echo "      $METALLIB"
