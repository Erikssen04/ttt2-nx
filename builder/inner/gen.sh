#!/bin/bash
# ttt2-nx builder, step 2 (inside the ttt2-nx-tools image): Tekken.rpx -> C++, as every console build since G165:
#   - cafe-recomp --reg-diet (R1 phase A: CR0/CR1/CTR/CA as locals), then the loop barriers (CAFE_NO_VOLATILE needs them);
#   - the five stack-local natives (nx/tools/gen_local_stack.py), made from the code WITHOUT --reg-diet (the tool reads
#     the plain ctx.cr form), as the tested console builds did.
# Checked on 2026-12-10: the result is byte for byte the local/gen of the console builds (257 shards + 5 .inc).
# Mounts: /src (repo, read-only), /game (read-only), /work (cache). Redone only when the RPX, cafe-recomp's sources
# or the two passes change.
set -euo pipefail

SRC=/src
RPX=/game/code/Tekken.rpx
WORK=/work
JOBS="${TTT2_JOBS:-$(nproc)}"

[ -f "$RPX" ] || { echo "ERROR: $RPX not found" >&2; exit 1; }

stamp=$( (sha256sum "$RPX" | cut -d' ' -f1
          find "$SRC/recomp" "$SRC/nx/tools/recomp_only.cmake.txt" "$SRC/nx/tools/loop_barriers_ttt2.py" \
               "$SRC/nx/tools/gen_local_stack.py" "$SRC/builder/inner/gen.sh" -type f \( -name '*.cpp' -o -name '*.h' \
               -o -name '*.hpp' -o -name '*.txt' -o -name '*.py' -o -name '*.sh' -o -name '*.cmake' -o -name '*.json' \
               -o -name '*.inc' \) -print0 | sort -z | xargs -0 cat) | sha256sum | cut -d' ' -f1)

if [ -f "$WORK/gen/.stamp" ] && [ "$(cat "$WORK/gen/.stamp")" = "$stamp" ] && [ -f "$WORK/gen/sources.cmake" ]; then
    echo "[2/6] Recompiled code is up to date (cached)"
    exit 0
fi

echo "[2/6] Recompiling Tekken.rpx to C++ (cafe-recomp)..."
rm -rf /tmp/p && mkdir -p /tmp/p
tr -d '\r' < "$SRC/nx/tools/recomp_only.cmake.txt" > /tmp/p/CMakeLists.txt
ln -sfn "$SRC/runtime" /tmp/p/runtime
cmake -S /tmp/p -B "$WORK/recomp-build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSRC="$SRC" >/dev/null
cmake --build "$WORK/recomp-build" --target cafe-recomp -j "$JOBS" | tail -n 1
RECOMP="$WORK/recomp-build/recomp/cafe-recomp"

rm -rf "$WORK/gen.new" "$WORK/gen.plain" "$WORK/gen"
t0=$(date +%s)
"$RECOMP" --reg-diet "$RPX" "$WORK/gen.new" | tail -n 2
python3 -I "$SRC/nx/tools/loop_barriers_ttt2.py" "$WORK/gen.new" | tail -n 1

echo "  Stack-local natives..."
"$RECOMP" "$RPX" "$WORK/gen.plain" | tail -n 1
python3 -I "$SRC/nx/tools/loop_barriers_ttt2.py" "$WORK/gen.plain" | tail -n 1
# The windows (bytes of the guest frame kept in a local array) are the ones runtime/src/title/nx_hot_funcs.cpp
# documents for each function.
for spec in 0358ED04:2736 08C171E4:4600 08BDE41C:2256 08C2ECA0:4160 08C343B4:3680; do
    fn=${spec%%:*}
    win=${spec#*:}
    python3 -I "$SRC/nx/tools/gen_local_stack.py" "$WORK/gen.plain" "$fn" "$WORK/gen.plain" --win "$win" > /tmp/gls.log 2>&1 \
        || { cat /tmp/gls.log >&2; echo "ERROR: gen_local_stack.py failed on $fn" >&2; exit 1; }
    cp "$WORK/gen.plain/nx_gen_$fn.inc" "$WORK/gen.new/"
done
rm -rf "$WORK/gen.plain"

echo "$stamp" > "$WORK/gen.new/.stamp"
mv "$WORK/gen.new" "$WORK/gen"
echo "  Generated code: $(ls "$WORK/gen" | wc -l) files, $(( $(date +%s) - t0 )) s"
