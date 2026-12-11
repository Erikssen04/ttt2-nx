#!/bin/sh
# ttt2-nx builder, step 3 (inside the ttt2-nx-devkit image): compiles ttt2-nx.nro with devkitA64 from the code of
# step 2, with the same configuration as the console builds: Release, uam (shader safety net) and the H.265
# movies on NVDEC (devkitPro's FFmpeg: GPL), without the renderer's per-draw counters (G219: the HUD shows
# Draws:0 and rec:0.0ms; measured on the console, slightly less CPU in fights). Mounts: /src (repo, read-only), /work (cache: gen/, build-nro/).
# Incremental: ninja only rebuilds what changed.
set -eu

SRC=/src
WORK=/work

# Each generated file asks GCC for ~1.3 GB of RAM: at most one job per 1.5 GB the container has.
mem_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
jobs_mem=$(( mem_kb / 1572864 ))
[ "$jobs_mem" -ge 1 ] || jobs_mem=1
JOBS="${TTT2_JOBS:-$(nproc)}"
[ "$JOBS" -le "$jobs_mem" ] || JOBS=$jobs_mem

[ -f "$WORK/gen/sources.cmake" ] || { echo "ERROR: no generated code in $WORK/gen (step 2)" >&2; exit 1; }

icon_args=""
if [ -f "$WORK/icon.jpg" ]; then
    icon_args="-DTTT2_NX_ICON=$WORK/icon.jpg"
else
    icon_args="-DTTT2_NX_ICON=$WORK/no-icon.jpg" # libnx's default icon
fi

echo "[3/6] Compiling ttt2-nx.nro with devkitA64 ($JOBS jobs; the first build takes 30-60 min)..."
# The generated sources keep the date they were written; a new gen/ means a full rebuild anyway.
cmake -S "$SRC" -B "$WORK/build-nro" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE=/opt/devkitpro/cmake/Switch.cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DTTT2_GENERATED_DIR="$WORK/gen" \
    -DTTT2_NX_UAM=ON \
    -DTTT2_NX_VIDEO=ON \
    -DTTT2_NX_NO_COUNTERS=ON \
    $icon_args >/dev/null
t0=$(date +%s)
cmake --build "$WORK/build-nro" --target ttt2-nx_nro -j "$JOBS" > "$WORK/build-nro.log" 2>&1 || {
    tail -n 40 "$WORK/build-nro.log" >&2
    echo "ERROR: the .nro build failed (full log: build-nro.log in the build cache)" >&2
    exit 1
}
echo "  ttt2-nx.nro: $(stat -c%s "$WORK/build-nro/ttt2-nx.nro") bytes, $(( $(date +%s) - t0 )) s"
