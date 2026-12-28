// The fighters' skeletons are finished before the scene that shows them is
// drawn.
//
// Each frame the title hands every fighter's bones to a worker thread as a
// job (sub_065D9E0C, by sub_05672C2C): it empties the fighter's matrices in
// the buffer the draws read, then fills them bone by bone (sub_065D9954).
// Before the scene is drawn the title waits for the five jobs there can be
// (sub_065D9F6C), but it asks its other worker, the one that makes the draw
// matrices: that one knows none of them and says at once that all is done.
// On the console the core the worker has for itself was always quick enough.
// Here it is a thread like any other: where the system lets it wait for some
// milliseconds, the frame was drawn with the bones of the frame before, or
// with empty ones, and a fighter was drawn out over the picture for one
// frame, by the motion blur of the next too.
//
// So the worker that has the jobs is asked as well (sub_02EF37D8, the same
// wait): a job that is done or was never there returns at once.
//
// For tests: TTT2_TEST_SKIN_LATE=n keeps every 16th job waiting for n ms, and
// TTT2_TEST_SKIN_WAIT=0 leaves the wait as the title has it.

#include "cafe/ppc_ops.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {
constexpr uint32_t kJobs = 0x10000 - 27020, kJobSize = 12, kMost = 5;
}

PPC_FUNC(sub_02EF37D8);
PPC_FUNC(sub_065D9954_orig);
PPC_FUNC(sub_065D9954) {
    static const int late = [] { const char* v = std::getenv("TTT2_TEST_SKIN_LATE"); return v != nullptr ? std::atoi(v) : 0; }();
    static std::atomic<uint32_t> count{0};
    if (late > 0 && count.fetch_add(1) % 16 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(late));
    sub_065D9954_orig(ctx, base);
}

PPC_FUNC(sub_065D9F6C_orig);
PPC_FUNC(sub_065D9F6C) {
    static const bool wait = [] { const char* v = std::getenv("TTT2_TEST_SKIN_WAIT"); return v == nullptr || std::strcmp(v, "0") != 0; }();
    const uint32_t manager = ctx.r[3];
    sub_065D9F6C_orig(ctx, base);
    for (uint32_t i = 0; wait && i < kMost; ++i) {
        ctx.r[3] = manager + kJobs + kJobSize * i;
        sub_02EF37D8(ctx, base);
    }
}
