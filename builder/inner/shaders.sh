#!/bin/bash
# ttt2-nx builder, step 4 (inside the ttt2-nx-devkit image): shaders.dkc + shadercache.bin from the player's own
# game (content/hdd/data002-003 + code/Tekken.rpx) and the code-free manifest nx/release/manifest.bin. Same steps
# as the shader caches verified on the console: the patched uam of nx/third_party/uam, the Gfx2 layer
# (--gfx2-ps) and glsl_fastload.py. Mounts: /src (read-only), /game (read-only), /work (cache: shaders/).
# Incremental: only new or changed GLSL is compiled again.
set -euo pipefail

SRC=/src
GAME=/game
WORK=/work
OUT="$WORK/shaders"
MANIFEST="$SRC/nx/release/manifest.bin"
JOBS="${TTT2_JOBS:-$(nproc)}"

echo "[4/6] Building the shader cache (shaders.dkc + shadercache.bin)..."
mkdir -p "$OUT/bin" "$OUT/extracted" "$OUT/glsl-uam" "$OUT/dksh"

UAM="$WORK/uam-build/uam"
uam_stamp=$(find "$SRC/nx/third_party/uam/src" -type f -print0 | sort -z | xargs -0 cat | sha256sum | cut -d' ' -f1)
if [ ! -x "$UAM" ] || [ "$(cat "$WORK/uam-build/.stamp" 2>/dev/null || true)" != "$uam_stamp" ]; then
    echo "  Building uam (patched, nx/third_party/uam)..."
    rm -rf "$WORK/uam-build"
    cmake -S "$SRC/nx/third_party/uam/src" -B "$WORK/uam-build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
    ninja -C "$WORK/uam-build" uam | tail -n 1
    echo "$uam_stamp" > "$WORK/uam-build/.stamp"
fi

TAG=$(python3 "$SRC/nx/tools/latte_tag.py" "$SRC")
echo "  Translator tag: $TAG"
tools_stamp=$( (echo "$TAG"; cat "$SRC/nx/tools/game_shaders_extract.cpp" "$SRC/runtime/src/title/archive.cpp" \
    "$SRC"/runtime/src/latte/*.cpp "$SRC"/runtime/src/latte/*.h) | sha256sum | cut -d' ' -f1)
if [ "$(cat "$OUT/bin/.stamp" 2>/dev/null || true)" != "$tools_stamp" ]; then
    echo "  Building the shader tools..."
    g++ -std=gnu++20 -O2 -I"$SRC/runtime/src" -I"$SRC/runtime/include" \
        "$SRC/nx/tools/game_shaders_extract.cpp" "$SRC/runtime/src/title/archive.cpp" \
        -static -lz -o "$OUT/bin/game_shaders_extract"
    g++ -std=gnu++20 -O2 -DCAFE_SHADER_NO_SHADERC "-DCAFE_LATTE_TAG=\"$TAG\"" \
        -I"$SRC/runtime/src" -I"$SRC/runtime/include" \
        "$SRC/runtime/src/latte/cafe_shader_main.cpp" "$SRC/runtime/src/latte/decode.cpp" \
        "$SRC/runtime/src/latte/disassemble.cpp" "$SRC/runtime/src/latte/environment.cpp" \
        "$SRC/runtime/src/latte/isa.cpp" "$SRC/runtime/src/latte/translate.cpp" \
        -o "$OUT/bin/cafe-shader"
    echo "$tools_stamp" > "$OUT/bin/.stamp"
fi

t0=$(date +%s)
"$OUT/bin/game_shaders_extract" "$GAME" "$OUT/extracted" --manifest "$MANIFEST" | tail -n 2
"$OUT/bin/cafe-shader" build-pc "$OUT" "$OUT/extracted" "$MANIFEST" --gfx2-ps | tail -n 2

tmp=$(mktemp -d)
python3 "$SRC/nx/tools/glsl_fastload.py" "$OUT/glsl-raw" "$tmp" | tail -n 1
changed=0
for f in "$tmp"/*.glsl; do
    n=${f##*/}
    if ! cmp -s "$f" "$OUT/glsl-uam/$n"; then
        cp "$f" "$OUT/glsl-uam/$n"
        rm -f "$OUT/dksh/${n%.glsl}.dksh"
        changed=$((changed + 1))
    fi
done
rm -rf "$tmp"
echo "  GLSL new or changed: $changed"

compile_one() {
    f="$1"; out="$2"; uam="$3"; n=${f##*/}; n=${n%.glsl}
    [ -s "$out/dksh/$n.dksh" ] && exit 0
    case $n in vs_*) st=vert;; *) st=frag;; esac
    "$uam" -s $st -o "$out/dksh/$n.dksh" "$f" > "$out/dksh/$n.err" 2>&1 && rm -f "$out/dksh/$n.err" \
        || { rm -f "$out/dksh/$n.dksh"; echo "  uam failed: $n"; }
}
export -f compile_one
find "$OUT/glsl-uam" -name "*.glsl" -print0 | xargs -0 -n1 -P"$JOBS" bash -c 'compile_one "$3" "$1" "$2"' _ "$OUT" "$UAM" # xargs appends the file
failed=$(find "$OUT/dksh" -name "*.err" | wc -l)
echo "  uam: $(find "$OUT/dksh" -name "*.dksh" | wc -l) shaders ($failed failed)"
"$OUT/bin/cafe-shader" pack "$OUT/dksh" "$OUT/shaders.dkc" | tail -n 1
[ -s "$OUT/shaders.dkc" ] && [ -s "$OUT/shadercache.bin" ] || { echo "ERROR: shader cache not written" >&2; exit 1; }
echo "  shaders.dkc $(stat -c%s "$OUT/shaders.dkc") bytes, shadercache.bin $(stat -c%s "$OUT/shadercache.bin") bytes, $(( $(date +%s) - t0 )) s"
# A shader uam cannot compile is not fatal: the console compiles it itself if the game ever needs it.
