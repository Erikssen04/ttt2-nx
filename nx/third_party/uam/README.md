# uam: ttt2-nx patches (outside the uam tree)

The uam that compiles the shaders lives in `src/` (since G204; an exact copy of `local/uam-src`, which is SwitchWakerHD's
with its patches 1–10, see `src/PATCHES.md`; zlib and MIT licences, nothing from the game). It is used by the PC builder
(`nx/tools/build_pc_shaders.sh`) and by the nro, which compiles on the console the shaders missing from `shaders.dkc`
(G204, `uamlib`). This folder also holds our own experimental patches, as diffs against that copy (not applied in `src/`).

## `s2o-lazy-barriers.patch` (S2-O, G51)

`diff -ruN local/uam-src/mesa-imported/codegen local/uam-src-s2o/mesa-imported/codegen`. Everything is driven by
environment variables; without them the binary produces the same bytes as `local/uam-build/uam` (checked: identical
faststore `shaders.dkc`, `ae85ed6d…`).

- `UAM_LAZY_BARRIERS=1`: the Maxwell scheduler (`SchedDataCalculatorGM107`) waits on dependency barriers at the
  **first use** of the register, also in later blocks, instead of waiting on all 6 on entry to every block with
  predecessors. Barriers still pending at the end of a block are passed on to its successors (topological order of
  `iteratorCFG`). Loop headers (back edges) and empty blocks that cannot inherit still wait on everything, as upstream
  does. Only the control words change (checked on the 48 stream-out VS).
- `UAM_VERIFY_BARRIERS=1`: an independent static verifier. It walks the blocks with the final control codes, tracks
  every variable-latency instruction in flight (registers it will write; registers it still has to read) and counts
  the instructions that touch them before the wait. Result: 0 violations across the 2,687 shaders, with and without
  `UAM_LAZY_BARRIERS`. Mutation test: with `UAM_LAZY_BREAK=1` (inherited barriers are dropped), 6,842 violations in
  `vs_20632ae9…`.
- `UAM_PRINT_IR=1`: dumps the nv50 IR after register allocation (≈ SASS, without the control codes).

Known limitation of the model: in a divergent `if/else`, the warp runs one side and then the other, and there is no
edge between them. A load in flight on one side is not waited on in the other. This is correct because registers are
per thread and the two sides have disjoint threads.

Rebuild: copy `local/uam-src` to `local/uam-src-s2o`, apply the diff (`patch -p1` from
`local/uam-src-s2o/mesa-imported/codegen`, stripping the prefix) and build with
`cmake -S local/uam-src-s2o -B local/uam-build-s2o -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C local/uam-build-s2o uam`
(Docker `devkitpro/devkita64`). The package is made with `local/shader-deko/pack_dkc36_lazybar.sh`.
