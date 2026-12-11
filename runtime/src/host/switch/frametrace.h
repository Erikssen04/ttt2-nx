#pragma once

// nx (S2-J): a per-frame event trace with exact times, for the order of things in a long frame (G41): when the
// main thread waits for NU::CommandManager and kicks it, when the worker wakes and releases, the GPU waits
// (timestamps, vsync), each submission through the command processor and deko3d, each retirement, and the
// display's ticks and flips.
//
// Started by [dev] in settings.ini:
//   TTT2_NX_FRAME_TRACE=<start s>:<seconds>   e.g. 150:40 (seconds after start-up)
//   TTT2_NX_FRAME_TRACE=<start s>:0:ring      S2-R: from <start s> on, as a ring (S2-T: the last ~95 s are kept), until
//                                             ZL + R3 + D-pad down is pressed (host/switch/diag.h); then written.
//                                             G132: each press writes a file of its own and the ring starts again
//                                             (up to 20 files: frametrace.bin, frametrace-2.bin...).
// Times are kept in units of 16 system ticks (0.83 us; wraps after an hour); tick_hz in the file says so.
// Events go to a preallocated ring (allocated only when the variable is set; 12 B each) without locks; when the
// window ends (or the ring is full) it is written once to logs/frametrace.bin (S2-T: -2, -3... if there is one). nx/tools/frametrace.py reads it.
// When the variable is not set, ft() is one relaxed load and a branch.

#include <atomic>
#include <cstdint>

namespace cafe::host::nx {

enum FtEvent : uint16_t {
    // main thread (guest wrappers in title/nx_hot_funcs.cpp)
    kFtMainFenceBegin = 1, // sub_089C4020 (vtable+140): waits for the worker's fence; arg = object
    kFtMainFenceEnd = 2,
    kFtMainKick = 3, // sub_089C4010 (vtable+132): launches the worker; arg = object
    // NU::CommandManager worker
    kFtWorkerWaitBegin = 4, // sub_089F0840 called from 089C474C (waits for work)
    kFtWorkerWake = 5,      // ... returns
    kFtWorkerRelease = 6,   // sub_089F07BC called from 089C4784 (frees the fence)
    // runtime
    kFtWaitTsBegin = 10, // gpu::wait_timestamp; arg = the timestamp waited for
    kFtWaitTsEnd = 11,   // arg = the retired timestamp then
    kFtVsyncBegin = 12,  // gpu::wait_for_vsync; arg = the vsync count waited for
    kFtVsyncEnd = 13,
    kFtSubmit = 14,      // gpu::submit (cbpool::submit_main and the others); arg = timestamp
    kFtCpBegin = 15,     // the command processor takes a submission; arg = timestamp
    kFtCpEnd = 16,       // ... has recorded it (before its flush); arg = timestamp
    kFtDkFlush = 17,     // deko3d flush (dkQueueSubmitCommands + dkQueueFlush); arg = submission value
    kFtSwap = 18,        // the command processor reaches the swap (before present)
    kFtAcquireBegin = 19, // dkQueueAcquireImage
    kFtAcquireEnd = 20,   // arg = image
    kFtPresent = 21,      // dkQueuePresentImage returned; arg = the present's submission value
    kFtRetireDone = 22,   // the retirement thread saw the GPU finish; arg = submission value
    kFtRetireTs = 23,     // a timestamp retired; arg = timestamp
    kFtFrameReady = 24,   // frame_ready(); arg = frames ready
    kFtTick = 25,         // display timer tick; arg = vsync count
    kFtFlip = 26,         // a flip at that tick; arg = flips
    kFtCpIdleBegin = 27,  // the command processor waits for work
    kFtAdaptive = 28,     // S2-K: a late frame flips at once, as a tick of its own; arg = frames ready
    // S2-R: what the renderer does the first time it meets a texture or a shader (the stutter at a stage's start, G56)
    kFtTexBegin = 29,     // load_texture() checks a texture (hash of its guest memory); arg = guest address
    kFtTexHashed = 30,    // ... the hash is done; arg = 1 if unchanged (nothing to load)
    kFtTexEnd = 31,       // ... detiled and uploaded; arg = bytes
    kFtShaderBegin = 32,  // shader() is not in its caches: translation, lookup in shaders.dkc, load; arg = stage (0 VS, 1 PS)
    kFtShaderEnd = 33,    // arg = code bytes loaded (0: translated again into a module already loaded, or failed)
    kFtFrameEnd = 34,     // the renderer ends a frame (after its present); arg = frame number
    // S2-V: where the recording of a long frame goes (G62: ~34 ms of the stage's first frame had no event)
    kFtRecSplit = 35,     // after kFtFrameEnd of a frame over 25 ms, one per category with time: arg = cat << 24 | time (0.83 us)
    kFtProfStart = 36,    // unused (kept so the record numbers stay the same)
    // S2-W: right before kFtTexEnd, how the fast path wrote the levels: arg = 1 through scratch_ + memcpy, 2 straight
    // into the upload memory (uncached), 0 neither (old path, report, 24-bit depth, check)
    kFtTexPath = 37,
    // G132: the GPU time of each segment (a run of draws into the same targets) of a finished submission, from the
    // renderer's timestamps (TTT2_NX_GPU_TIMING; read when the slot is reused, about a frame later). For each
    // submission: kFtGpuSlot, then per segment kFtGpuSegTarget, kFtGpuSegSize and kFtGpuSegTime.
    kFtGpuSlot = 38,      // arg = the submission value (the kFtDkFlush that sent it)
    kFtGpuSegTarget = 39, // arg = guest address of the first colour target (or of depth; 0: none, e.g. start or present)
    kFtGpuSegSize = 40,   // arg = width << 18 | height << 4 | colour targets << 1 | depth (label's low 32 bits)
    kFtGpuSegTime = 41,   // arg = GPU timer ticks >> 6 (9.6 per us at 614.4 MHz) << 8 | draws (255 at most)
    // Build 5 (G134): a blank of the real display (vi's vsync event; TTT2_NX_HOST_VSYNC measure or 1).
    kFtHostVsync = 42,    // arg = presents since the previous blank (255 at most) << 8 | blanks passed (1-4)
    // G154: right after kFtTexHashed, the hash of the texture's guest memory (low ^ high 32 bits): a video's frames
    // repeated or skipped by the title's decoder show as the same hash in two buffers (frametrace.py --video).
    kFtTexHash = 43,
};

extern std::atomic<bool> g_ft_on;
void ft_record(uint16_t id, uint32_t arg);

inline void ft(uint16_t id, uint32_t arg = 0) {
    if (g_ft_on.load(std::memory_order_relaxed)) [[unlikely]] ft_record(id, arg);
}

// S2-V: exclusive time of the command processor's thread per category, summed per renderer frame. A scope charges the
// time since the last change to the category it interrupts, so the categories add up to the time inside the
// outermost scope (kRcCp: from kFtCpBegin to kFtCpEnd). Thread-local; nothing is measured while the trace is off.
enum RecCat : uint8_t {
    kRcCp = 0,        // the command processor itself (packets, registers), outside the calls below
    kRcDraw,          // draw(), outside what follows
    kRcTexResolve,    // finding the textures and samplers of a draw (descriptors), outside loads
    kRcTexLoad,       // load_texture(): hash, detile, upload
    kRcTexBlocks,     // blocks_from_targets()
    kRcShader,        // shader() misses: translation, shaders.dkc, SD translations, module load
    kRcIndices,       // a draw's index buffer: cache lookup, hash, conversion
    kRcClear,         // clear_color / clear_depth_stencil
    kRcCopySurface,   // copy_surface
    kRcResolve,       // resolve_color
    kRcConvertDepth,  // convert_depth
    kRcScan,          // copy_to_scan_buffer
    kRcInvalidate,    // invalidate
    kRcCpuWrote,      // cpu_wrote
    kRcFlush,         // flush(): dkQueueSubmitCommands + dkQueueFlush
    kRcSlotWait,      // begin_slot() waiting for the GPU to free a slot
    kRcImageAlloc,    // create_image / alloc_image
    kRcEvict,         // evict_images
    kRcSwap,          // swap(): present, acquire, the heartbeat
    kRcCount
};

void rc_enter(uint8_t cat);
void rc_leave();
// Emits kFtRecSplit for each category with time if `emit`, and starts the next frame's sums.
void rc_frame_end(bool emit);

struct RcScope {
    bool on;
    explicit RcScope(uint8_t cat) : on(g_ft_on.load(std::memory_order_relaxed)) {
        if (on) [[unlikely]] rc_enter(cat);
    }
    ~RcScope() {
        if (on) [[unlikely]] rc_leave();
    }
    RcScope(const RcScope&) = delete;
    RcScope& operator=(const RcScope&) = delete;
};

// The name of the calling thread in the trace (guest threads: "OSThread/core"; runtime threads: their role).
void ft_thread_name(const char* name);

// Reads TTT2_NX_FRAME_TRACE and, if set, allocates the ring and starts the thread that opens and closes it.
void ft_start_from_env();

} // namespace cafe::host::nx
