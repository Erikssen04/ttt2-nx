// nx F2.2-F2.3: the deko3d backend (nx/docs/F2_DISENO.md).
//
// F2.2a: device, queue and a ring of command buffers with fences behind flush()/wait_for()/sync(), and guest
// memory (MEM2 and MEM1) mapped for the GPU in place: memblocks over the guest window itself (decision D2,
// plan A; on the console since F2.2a).
// F2.2b: presentation. A swapchain of three 1280x720 images on the default window, a white mark moving across
// the bottom every frame. [dev] TTT2_NX_PRESENT=0 leaves it out.
// F2.2c: render targets (images by address, format and size, as gpu/vulkan/targets.cpp), clears, scan-out.
// F2.3a: draws. Shaders are translated in the deko dialect (latte/translate.h) and their compiled DKSH looked up
// in sdmc:/switch/ttt2-nx/shaders.dkc by the GLSL's key; a shader missing there is written to
// logs/missing-shaders/ for the next harvest and its draws are skipped. The state of each draw comes from the
// Latte registers as in gpu/vulkan/draw.cpp (deko3d binds state directly: no pipelines). Until F2.4 every
// texture slot got a 1x1 opaque mid-grey texture (now only those that cannot be made).
// [dev] TTT2_NX_FLIP_FACE=1 swaps the front face, TTT2_NX_FLIP_VIEWPORT=1 turns the viewport upside down (to
// check on the console, without a build, the two conventions that differ between Vulkan and deko3d).
// Cache coherence (decision D2): what the CPU wrote is flushed by DCFlushRange and cpu_wrote()
// (host/switch/guest_memory.h).
// F2.3c: [dev] TTT2_NX_GPU_CHECK=1 reads back, every heartbeat, what the GPU sees (the console showed nothing
// where Ryujinx draws): 64 KiB of the last draw's vertex buffer and constant buffer copied by the GPU from guest
// memory and compared with the CPU's view (before and after cleaning the CPU's cache), and the scan image and the
// composed swapchain image written as BMP files to logs/frames/.
// F2.3d: the files are written by another thread (written from the gpu thread they stalled it ~6 s each on the
// console and the title asserted on its GPU wait), the guest checks run first, and the target the title last
// copied to the scan buffer is read back too (the scan image was black on the console: draws or the blit?).
// F2.3e: the console's target held only its clear (draws wrote nothing there, Ryujinx draws): a draw self-test on
// every check heartbeat, into an image of its own: (a) a triangle with fixed shaders of ours (selftest/, compiled
// with uam in the build) and no buffers, (b) the same reading MEM2 through the 1 GiB storage buffers in both
// stages and its colours from a uniform buffer, (c) the next draw of the title into the scan source target replayed
// with depth, blend and cull off and the whole scissor, and (c') replayed before it with the title's own state
// (depth writes off). [dev] TTT2_NX_INVALIDATE=1 drops the GPU's descriptor and shader caches at the start of each
// command buffer and after shader code is loaded (plume's deko3d backend does; Ryujinx has no such caches).
// F2.3f: on the console (a) and (b) draw and the replays of the title's draw change nothing: the replay also runs
// (d) with our PS, (e) with our VS and (f) with its shaders loaded again into fresh code memory.
// F2.3i: [dev] TTT2_NX_GPU_TIMING=1 writes GPU timestamps (DkCounter_Timestamp) at the start and end of every
// submission, at every change of render targets, at the scan blit and at the presentation; they are read when the
// slot is reused and every heartbeat reports the GPU busy and idle per frame and the passes that took longest (on the
// console the gpu thread waited ~19 ms per frame for slots in a fight: the GPU, not the CPU, set the frame rate).
// F2.3j: on the console the GPU was busy 21-22 ms and idle 6-7 ms per frame in a fight, 60 % of it in one 640x720
// pass. [dev] TTT2_NX_KICK_DRAWS=N submits what was recorded every N draws (dkCmdBufFinishList, no fence: the slot
// goes on), so the GPU starts on a long pass while the rest is recorded instead of waiting for the title's next
// event. TTT2_NX_GPU_TIMING=2 marks every draw, with its fragment and vertex shader invocations, and also reports
// the shader pairs that took longest (each mark flushes the tiled cache: the times are inflated, the ranking holds).
// F2.4: textures (gpu/vulkan/textures.cpp, simplified). By the seven resource words: a render target at the
// texture's address that the GPU wrote after the CPU last wrote that memory is sampled where it is when its size
// is the texture's (a depth buffer always: a depth compare needs it), or its level 0 is copied into the texture's
// image; otherwise the texture is detiled from guest memory by the CPU (gpu/tiling.cpp) and copied in, and checked
// again (a hash of its memory) after the CPU wrote that memory. Samplers from the sampler words. Descriptors are
// only ever added (8192 images, 2048 samplers), never rewritten; one barrier before a draw covers copies into
// textures, new descriptors and targets rendered and then sampled. Not yet: packed 16-bit formats, MSAA and 1D
// array textures (they get the grey one), GX2CopySurface and resolves (no-ops), freeing textures and images.
// F2.5c: the fighters' clothes came out light grey on the console. The title compresses textures on the GPU, one
// 64- or 128-bit texel per 4x4 block (BC1 over R16G16B16A16, BC3 over R32G32B32A32; gpu/vulkan/textures.cpp,
// load_texture_from_targets); render targets were only taken for uncompressed textures, so those were read from
// guest memory, where the GPU never wrote them. Now each level of a compressed texture over targets of its block
// size is copied from its target through a buffer (deko3d copies no image between compressed and uncompressed).
//
// Threads: every Backend call comes from the command processor's thread, wait_for() from the retirement
// thread. A fence is filled in when its command list is submitted (dkQueueFlush), so submission and the
// fences are under one mutex; wait_for() copies its fence under it and waits on the copy.

#include "gpu/backend.h"
#include "gpu/gpu.h" // build 5: note_present
#include "gpu/deko3d/formats.h"
#include "gpu/deko3d/shader_compiler.h" // G204
#include "gpu/latte.h"
#include "gpu/tiling.h"
#include "gx2/internal.h"
#include "gx2/types.h"
#include "host/switch/debug_menu.h"
#include "host/switch/diag.h"
#include "host/switch/stats_log.h" // nx G218

// G219: the per-draw statistics counters and the draw timing (HUD "rec", the 10 s report). With TTT2_NX_NO_COUNTERS
// (CMake option of the same name) they are compiled out, to measure what they cost; the HUD then shows 0 for them.
#ifdef TTT2_NX_NO_COUNTERS
#define NX_STAT(...) ((void)0)
#else
#define NX_STAT(...) __VA_ARGS__
#endif
#include "host/switch/frametrace.h" // nx (S2-J)
#include "host/switch/guest_memory.h"
#include "latte/program.h"
#include "latte/shader_abi.h"
#include "latte/shader_cache.h"
#include "latte/translate.h"

#include "cafe/layout.h"
#include "cafe/runtime.h"

#include <deko3d.h>

#include <optional> // S2-V
#include <switch.h>
#include <sys/stat.h>
#include <dirent.h> // G204

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <cmath>

#include "nx_st_guest_fs_dksh.h"
#include "nx_st_guest_vs_dksh.h"
#include "nx_st_probe_vs_dksh.h"
#include "nx_st_tex_fs_dksh.h"
#include "nx_fxaa_fs_dksh.h"
#include "nx_gsr1_fs_dksh.h"
#include "nx_st_solid_fs_dksh.h"
#include "nx_st_tri_vs_dksh.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <ctime>
#include <deque>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <condition_variable> // S3-X
#include <functional>
#include <mutex>
#include <pthread.h>
#include <system_error>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cafe::gpu {
namespace {

using namespace latte;
namespace deko_abi = latte::abi::deko;

constexpr uint32_t kSlots = 16;                 // command buffers in flight (>2 frames at ~7 submissions/frame)
constexpr uint32_t kFences = 32;                // one per submission, reused in turn (> kSlots: see wait_for)
constexpr uint32_t kCmdMemory = 1u << 20;       // commands per slot (16 * 1 MiB = 16 MiB total)
constexpr uint32_t kArenaSize = 4u << 20;       // per slot: draw constants, registers, indices (16 * 4 MiB = 64 MiB)
constexpr uint32_t kIdxCacheBytes = 16u << 20;  // P8b: static guest index buffer cache (CpuCached|GpuCached)
constexpr uint32_t kCodeMemory = 32u << 20;     // shader code
constexpr uint32_t kImagePoolBlock = 64u << 20; // image memory comes in blocks of this size (or one image's)
// F2.5s: images of targets and textures unused for kEvictAfterFrames are freed (oldest first) while the images in use
// pass kImageBudget; when a memory block cannot be made, all unused for kEvictUrgentFrames (> the submissions in
// flight: kSlots, at least one per frame) go. Their memory and descriptors are reused.
constexpr uint64_t kImageBudget = 448ull << 20;
constexpr uint64_t kEvictAfterFrames = 300, kEvictUrgentFrames = 16, kEvictCheckFrames = 60;
constexpr uint32_t kScreenWidth = 1280, kScreenHeight = 720;
constexpr const char* kDkcPath = "sdmc:/switch/ttt2-nx/shaders.dkc";
// G204: the DKSH of the shaders compiled on the console (shader_compiler.h), loaded with shaders.dkc at start-up.
constexpr const char* kLocalShaderDir = "sdmc:/switch/ttt2-nx/shaders-local";
constexpr const char* kMissingDir = "sdmc:/switch/ttt2-nx/logs/missing-shaders";
constexpr const char* kRecDir = "sdmc:/switch/ttt2-nx/shaderrec"; // B1 (G172): latte/shader_cache.h
constexpr const char* kRecDraws = "sdmc:/switch/ttt2-nx/shaderrec/draws.bin";
constexpr const char* kFramesDir = "sdmc:/switch/ttt2-nx/logs/frames";
constexpr const char* kDumpsDir = "sdmc:/switch/ttt2-nx/logs/dumps"; // F2.5o
constexpr const char* kVariantsDir = "sdmc:/switch/ttt2-nx/variants"; // F2.5p: <ps|vs>_<key>_<n>.dksh
constexpr uint32_t kImageBytes = kScreenWidth * kScreenHeight * 4; // an RGBA8 1280x720 image, linear
constexpr uint32_t kGuestCheckBytes = 64u << 10;                   // per guest range checked
constexpr uint32_t kGuestChecks = 3;                               // vertex buffer, constants, static data
// Readback layout: scan image, swapchain image, scan source target (up to kImageBytes of its rows), the self-test
// image twice (F2.3e: (a)/(b), then (c) and (c') of the replay), guest checks.
constexpr uint32_t kSelfTestAt = 3 * kImageBytes;
constexpr uint32_t kReplays = 6; // F2.3f: (c), (c'), (d), (e), (f); F2.3g: (h)
constexpr uint32_t kGuestCheckAt = kSelfTestAt + kReplays * kImageBytes;
constexpr uint32_t kProbeAt = kGuestCheckAt + kGuestChecks * kGuestCheckBytes; // F2.3g (g): st_probe_vs.glsl
constexpr uint32_t kProbeVec4s = 116, kProbeBytes = 4096;
constexpr uint32_t kReadbackSize = kProbeAt + kProbeBytes;
constexpr uint32_t kMaxFrameDumps = 20;                            // heartbeats with images written (SD space)
// F2.3i: GPU timestamps, 16 bytes each, per slot; the labels of the segments that are not passes of a target.
constexpr uint32_t kTimingMarks = 256, kTimingMarksPerDraw = 4096; // (TTT2_NX_GPU_TIMING=1, =2)
constexpr uint32_t kTimingStride = 48; // timestamp, fragment and vertex shader invocations (16 bytes each)
constexpr uint64_t kLabelEnd = 0, kLabelStart = 1, kLabelPresent = 2, kLabelScan = 3;
// F2.4: descriptor sets (image descriptor 0 is the grey texture; samplers 0 and 1 its plain and compare samplers),
// uploads that go through the slot's arena (bigger ones get a memory block of their own) and the pages by which a
// CPU write finds the textures over it.
constexpr uint32_t kImageDescriptors = 8192, kSamplerDescriptors = 2048, kDescriptorBytes = 32;
constexpr uint32_t kSamplerDescriptorsAt = kImageDescriptors * kDescriptorBytes;
constexpr uint32_t kDescriptorBlock = kSamplerDescriptorsAt + kSamplerDescriptors * kDescriptorBytes;
constexpr uint32_t kUploadInArena = 2u << 20;
constexpr uint32_t kTexturePageShift = 16;
// F2.5i: the draws that compress a texture level (TTT2_NX_BLOCK_PROBE): how many, the memory their read-backs share
// (256 bytes of constants, then the target), where the targets go.
constexpr uint32_t kBlockProbes = 48, kBlockProbeMemory = 8u << 20, kBlockProbeTargetAt = 512;
constexpr const char* kBlocksDir = "sdmc:/switch/ttt2-nx/logs/blocks";
// F2.5k: level copies from targets into compressed textures checked (TTT2_NX_MIP_CHECK): how many, their memory, how
// many pairs (target, texture level) written to logs/blocks when they differ.
constexpr uint32_t kMipChecks = 120, kMipCheckMemory = 16u << 20, kMipCheckFiles = 12;
// F2.5j: colour targets up to this size go back to guest memory after the GPU writes them (as gpu/vulkan/targets.cpp
// does: the title reads some with the CPU, e.g. its exposure from a 64x64 luminance target); staging buffers for them.
constexpr uint32_t kWriteBackBytes = 64u << 10, kWriteBackStaging = 64;
// G147 c: while the title reads larger targets with the CPU (gpu::cpu_read_targets: PAINT's 256 x 256 strokes), staging
// buffers of this size, made the first time one is needed.
constexpr uint32_t kCpuReadBytes = 256u << 10, kCpuReadStaging = 8;

void ring_dump_of(void* renderer); // (after the class) the ring of draws not yet finished

void dk_debug(void* user, const char* context, DkResult result, const char* message) {
    std::fprintf(stderr, "ttt2: deko3d: %s: result %d: %s\n", context ? context : "?", static_cast<int>(result),
                 message ? message : "");
    // F2.5e: the fault is often noticed in a later submit (no fence wait to dump from): dump at the first fault line.
    static bool dumped = false;
    if (user != nullptr && !dumped && message != nullptr && std::strstr(message, "page fault") != nullptr) {
        dumped = true;
        ring_dump_of(user);
    }
}

void report_once(const char* what, uint32_t value) {
    static std::vector<std::pair<std::string, uint32_t>> seen;
    for (const auto& s : seen) {
        if (s.first == what && s.second == value) return;
    }
    seen.emplace_back(what, value);
    std::fprintf(stderr, "ttt2: deko3d: %s (0x%X)\n", what, value);
}

uint64_t fnv(const void* data, size_t size, uint64_t h = 0xCBF29CE484222325ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

// Fast hash of guest data, 8 bytes at a time (gpu/vulkan/textures.cpp).
uint64_t hash_bytes(const uint8_t* data, size_t size) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ size;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t v;
        std::memcpy(&v, data + i, 8);
        h = (h ^ (v * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
        h ^= h >> 29;
    }
    for (; i < size; ++i) h = (h ^ data[i]) * 0x100000001B3ull;
    return h;
}

// nx (S2-U): a texture change detector at memory speed. hash_bytes() is one chain of dependent multiplies (~0.9 GB/s
// on the console: 23 ms for a stage's first frame, G61); this keeps four 64-bit lanes in two NEON registers, xxh3's
// accumulate step (32x32 -> 64 product plus the swapped input) with a key that changes with every 32-byte stripe (so
// moved stripes do not cancel), then a scalar finish. Only compared with itself (Texture::hash of a fast texture).
uint64_t hash_bytes_fast(const uint8_t* data, size_t size) {
    uint64x2_t a0 = vdupq_n_u64(0x9E3779B97F4A7C15ull ^ size), a1 = vdupq_n_u64(0xC2B2AE3D27D4EB4Full ^ size);
    uint64x2_t k0 = {0xBF58476D1CE4E5B9ull, 0x94D049BB133111EBull}, k1 = {0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    const uint64x2_t step = vdupq_n_u64(0x9E3779B97F4A7C15ull);
    size_t i = 0;
    for (; i + 32 <= size; i += 32) {
        const uint64x2_t d0 = vreinterpretq_u64_u8(vld1q_u8(data + i));
        const uint64x2_t d1 = vreinterpretq_u64_u8(vld1q_u8(data + i + 16));
        const uint64x2_t x0 = veorq_u64(d0, k0), x1 = veorq_u64(d1, k1);
        a0 = vaddq_u64(a0, vextq_u64(d0, d0, 1));
        a1 = vaddq_u64(a1, vextq_u64(d1, d1, 1));
        a0 = vmlal_u32(a0, vmovn_u64(x0), vshrn_n_u64(x0, 32));
        a1 = vmlal_u32(a1, vmovn_u64(x1), vshrn_n_u64(x1, 32));
        k0 = vaddq_u64(k0, step);
        k1 = vaddq_u64(k1, step);
    }
    uint64_t lanes[4];
    vst1q_u64(lanes, a0);
    vst1q_u64(lanes + 2, a1);
    uint64_t h = hash_bytes(data + i, size - i); // the tail (< 32 bytes)
    for (uint64_t v : lanes) {
        h = (h ^ (v * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
        h ^= h >> 29;
    }
    return h;
}

inline uint64_t hash_u32s(const uint32_t* w, uint32_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    uint32_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const uint64_t v = uint64_t{w[i]} | (uint64_t{w[i + 1]} << 32);
        h = (h ^ (v * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
        h ^= h >> 29;
    }
    if (i < n) {
        h = (h ^ (uint64_t{w[i]} * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
        h ^= h >> 29;
    }
    return h;
}

// P8b: specialized NEON/unbranched guest index converter (16-bit direct when safe, else 32-bit).
void convert_indices(void* dst, const uint8_t* source, uint32_t count, bool immediate, bool wide,
                     uint32_t swap, bool restart, uint32_t marker, bool use_u16) {
    if (use_u16) {
        auto* out16 = static_cast<uint16_t*>(dst);
        if (immediate) {
            const auto* words = reinterpret_cast<const uint32_t*>(source);
            uint32_t i = 0;
            for (; i + 1 < count; i += 2) {
                const uint32_t w = __builtin_bswap32(words[i >> 1]);
                out16[i] = static_cast<uint16_t>(w & 0xFFFFu);
                out16[i + 1] = static_cast<uint16_t>(w >> 16);
            }
            if (i < count) {
                const uint32_t w = __builtin_bswap32(words[i >> 1]);
                out16[i] = static_cast<uint16_t>(w & 0xFFFFu);
            }
            return;
        }
        if (swap == 0) {
            std::memcpy(out16, source, size_t{count} * 2);
            return;
        }
        uint32_t i = 0;
#if defined(__aarch64__)
        for (; i + 8 <= count; i += 8) {
            const uint8x16_t v = vld1q_u8(source + size_t{i} * 2);
            vst1q_u8(reinterpret_cast<uint8_t*>(out16 + i), vrev16q_u8(v));
        }
#endif
        for (; i < count; ++i) {
            uint16_t h;
            std::memcpy(&h, source + size_t{i} * 2, 2);
            out16[i] = static_cast<uint16_t>((h >> 8) | (h << 8));
        }
        return;
    }

    auto* out = static_cast<uint32_t*>(dst);
    if (immediate) {
        const auto* words = reinterpret_cast<const uint32_t*>(source);
        if (wide) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t v = __builtin_bswap32(words[i]);
                out[i] = (restart && v == marker) ? 0xFFFFFFFFu : v;
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t w = __builtin_bswap32(words[i >> 1]);
                const uint32_t v = (i & 1) ? (w >> 16) : (w & 0xFFFFu);
                out[i] = (restart && v == marker) ? 0xFFFFFFFFu : v;
            }
        }
        return;
    }
    if (wide) {
        if (!restart && swap == 0) {
            std::memcpy(out, source, size_t{count} * 4);
            return;
        }
        if (!restart && swap == 2) {
            uint32_t i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= count; i += 4) {
                const uint8x16_t v = vld1q_u8(source + size_t{i} * 4);
                vst1q_u8(reinterpret_cast<uint8_t*>(out + i), vrev32q_u8(v));
            }
#endif
            for (; i < count; ++i) {
                uint32_t v;
                std::memcpy(&v, source + size_t{i} * 4, 4);
                out[i] = __builtin_bswap32(v);
            }
            return;
        }
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t v;
            std::memcpy(&v, source + size_t{i} * 4, 4);
            if (swap == 2) v = __builtin_bswap32(v);
            else if (swap == 1) v = ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
            out[i] = (restart && v == marker) ? 0xFFFFFFFFu : v;
        }
        return;
    }
    // 16-bit guest -> 32-bit output (only when restart is active with marker != 0xFFFF).
    if (swap != 0) {
        for (uint32_t i = 0; i < count; ++i) {
            uint16_t h;
            std::memcpy(&h, source + size_t{i} * 2, 2);
            const uint32_t v = static_cast<uint16_t>((h >> 8) | (h << 8));
            out[i] = v == marker ? 0xFFFFFFFFu : v;
        }
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            uint16_t h;
            std::memcpy(&h, source + size_t{i} * 2, 2);
            out[i] = uint32_t{h} == marker ? 0xFFFFFFFFu : uint32_t{h};
        }
    }
}

// Calls f(page) for the texture pages of [address, end).
template <typename F>
void for_pages(uint32_t address, uint64_t end, F f) {
    if (end <= address) return;
    const uint64_t last = (end - 1) >> kTexturePageShift;
    for (uint64_t page = address >> kTexturePageShift; page <= last; ++page) f(static_cast<uint32_t>(page));
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

// An RGBA8 linear image as a 24-bit top-down BMP file, built in memory (F2.3c diagnostics). F2.3d: it is
// written by another thread in one fwrite; writing it line by line from the gpu thread took ~6 s per image on
// the console's SD and the title's GPU wait asserted.
std::vector<uint8_t> make_bmp(const uint8_t* rgba, uint32_t width, uint32_t height) {
    const uint32_t row = (width * 3 + 3) & ~3u, data = row * height;
    std::vector<uint8_t> out(54 + static_cast<size_t>(data));
    uint8_t* h = out.data();
    const auto put = [&](uint32_t at, uint32_t v) { std::memcpy(h + at, &v, 4); };
    h[0] = 'B';
    h[1] = 'M';
    put(2, 54 + data);
    put(10, 54);
    put(14, 40);
    put(18, width);
    put(22, static_cast<uint32_t>(-static_cast<int32_t>(height))); // top-down
    h[26] = 1;
    h[28] = 24;
    put(34, data);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* p = rgba + static_cast<size_t>(y) * width * 4;
        uint8_t* line = h + 54 + static_cast<size_t>(y) * row;
        for (uint32_t x = 0; x < width; ++x) {
            line[x * 3 + 0] = p[x * 4 + 2];
            line[x * 3 + 1] = p[x * 4 + 1];
            line[x * 3 + 2] = p[x * 4 + 0];
        }
    }
    return out;
}

struct DumpFile {
    std::string path;
    std::vector<uint8_t> bytes;
};

// S3-X (nx, 2026-11-29): ONE thread writes to the SD for the renderer (S2-T's translation cache, the frame dumps),
// started once with the renderer. Before, each write made a detached std::thread; after 8 stages of Arcade one of
// them failed with ENOMEM (std::system_error, 651 MiB of heap still free: G121) on the GPU thread -> std::terminate.
// No thread is made while the game runs any more; if this one cannot be made, the writes run where they are asked.
class SdWriter {
public:
    void start() {
        std::lock_guard lock(mutex_);
        if (tried_) return;
        tried_ = true;
        try {
            std::thread([this] { run(); }).detach();
            running_ = true;
        } catch (const std::system_error& e) {
            std::fprintf(stderr, "ttt2: deko3d: S3-X: SD writer thread not made (%s): writes run inline\n", e.what());
        }
    }
    void post(std::function<void()> job) {
        {
            std::lock_guard lock(mutex_);
            if (running_) {
                jobs_.push_back(std::move(job));
                cv_.notify_one();
                return;
            }
        }
        job();
    }

private:
    void run() {
        pthread_setname_np(pthread_self(), "sd writer");
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [this] { return !jobs_.empty(); });
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            job();
        }
    }
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    bool tried_ = false, running_ = false;
};

SdWriter& sd_writer() {
    static SdWriter writer;
    return writer;
}

std::atomic<bool> g_dump_writing{false};

// Writes the files on the SD writer; false (nothing written) while the previous batch is still being written.
bool write_files_async(std::vector<DumpFile> files) {
    bool idle = false;
    if (!g_dump_writing.compare_exchange_strong(idle, true)) return false;
    sd_writer().start(); // normally already started by load_persist()
    auto batch = std::make_shared<std::vector<DumpFile>>(std::move(files));
    sd_writer().post([batch] {
        for (const DumpFile& file : *batch) {
            FILE* f = std::fopen(file.path.c_str(), "wb");
            if (f == nullptr) continue;
            std::fwrite(file.bytes.data(), 1, file.bytes.size(), f);
            std::fclose(f);
        }
        g_dump_writing.store(false);
    });
    return true;
}

// 32-bit words that are not zero, and the first one (any format: alpha included, so "black" can still count).
void words_summary(const uint8_t* data, size_t bytes, uint32_t& nonzero, uint32_t& first) {
    nonzero = 0;
    first = 0;
    const auto* w = reinterpret_cast<const uint32_t*>(data);
    for (size_t i = 0; i < bytes / 4; ++i) {
        if (w[i] != 0) {
            if (nonzero == 0) first = w[i];
            ++nonzero;
        }
    }
}

// Pixels of an RGBA8 1280x720 image that are not black, and the first such pixel.
void image_summary(const uint8_t* rgba, uint32_t& lit, uint32_t& first_lit) {
    lit = 0;
    first_lit = 0;
    for (uint32_t i = 0; i < kScreenWidth * kScreenHeight; ++i) {
        uint32_t v;
        std::memcpy(&v, rgba + i * 4, 4);
        if ((v & 0x00FFFFFFu) != 0) {
            if (lit == 0) first_lit = v;
            ++lit;
        }
    }
}

// Address of the level a color/depth buffer view renders to, swizzle included (gpu/vulkan/targets.cpp).
uint32_t view_address(const gx2::Surface& s, uint32_t view_mip) {
    uint32_t address = s.image;
    if (view_mip != 0) {
        address = s.mipmaps;
        if (view_mip > 1) address += s.mip_level_offset[view_mip - 1];
    }
    if (gx2::is_macro_tiled(s.tile_mode) && view_mip < ((s.swizzle >> 16) & 0xFF)) address ^= s.swizzle & 0xFFFF;
    return address;
}

// Macro-tiled surfaces carry the bank/pipe swizzle in address bits 8-10.
uint32_t strip_swizzle(uint32_t address, uint32_t tile_mode) {
    return gx2::is_macro_tiled(tile_mode) ? address & ~0x700u : address;
}

// Latte (CB_BLENDn_CONTROL) blend factors and functions as deko3d's.
DkBlendFactor blend_factor(uint32_t f) {
    switch (f) {
    case 0: return DkBlendFactor_Zero;
    case 1: return DkBlendFactor_One;
    case 2: return DkBlendFactor_SrcColor;
    case 3: return DkBlendFactor_InvSrcColor;
    case 4: return DkBlendFactor_SrcAlpha;
    case 5: return DkBlendFactor_InvSrcAlpha;
    case 6: return DkBlendFactor_DstAlpha;
    case 7: return DkBlendFactor_InvDstAlpha;
    case 8: return DkBlendFactor_DstColor;
    case 9: return DkBlendFactor_InvDstColor;
    case 10: return DkBlendFactor_SrcAlphaSaturate;
    case 13: return DkBlendFactor_ConstColor;
    case 14: return DkBlendFactor_InvConstColor;
    case 15: return DkBlendFactor_Src1Color;
    case 16: return DkBlendFactor_InvSrc1Color;
    case 17: return DkBlendFactor_Src1Alpha;
    case 18: return DkBlendFactor_InvSrc1Alpha;
    case 19: return DkBlendFactor_ConstAlpha;
    case 20: return DkBlendFactor_InvConstAlpha;
    default: report_once("unsupported blend factor", f); return DkBlendFactor_One;
    }
}
DkBlendOp blend_op(uint32_t f) {
    switch (f) {
    case 1: return DkBlendOp_Sub;
    case 2: return DkBlendOp_Min;
    case 3: return DkBlendOp_Max;
    case 4: return DkBlendOp_RevSub;
    default: return DkBlendOp_Add;
    }
}
// Latte compare functions and stencil operations (0-7) are deko3d's minus one.
DkCompareOp compare_op(uint32_t v) { return static_cast<DkCompareOp>((v & 7) + 1); }
DkStencilOp stencil_op(uint32_t v) { return static_cast<DkStencilOp>((v & 7) + 1); }

struct DkshHeader {
    uint32_t magic, header_sz, control_sz, code_sz, programs_off, num_programs;
};

// F2.3e: the self-test image's clear (blue, alpha 0: no test colour has it) and the colours of the tests.
constexpr uint32_t kSelfTestClear = 0x00FF0000u; // RGBA8 words, R in the low byte
constexpr float kSelfTestClearF[4] = {0.0f, 0.0f, 1.0f, 0.0f};

// Pixels of an RGBA8 image other than `clear`, and its most common values with their counts.
std::string pixel_histogram(const uint8_t* rgba, uint32_t pixels, uint32_t clear, uint32_t& changed) {
    // The first 8 distinct values are counted, the rest only as "other" (a hash map per pixel was slow).
    std::vector<std::pair<uint32_t, uint32_t>> top;
    uint32_t other = 0;
    changed = 0;
    const auto* w = reinterpret_cast<const uint32_t*>(rgba);
    for (uint32_t i = 0; i < pixels; ++i) {
        const uint32_t v = w[i];
        changed += v != clear;
        if (!top.empty() && top.back().first == v) {
            ++top.back().second;
            continue;
        }
        bool found = false;
        for (auto& t : top) {
            if (t.first == v) {
                ++t.second;
                found = true;
                std::swap(t, top.back()); // (runs of one value are common: it is checked first next time)
                break;
            }
        }
        if (!found) {
            if (top.size() < 8) top.emplace_back(v, 1);
            else ++other;
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string out;
    char item[48];
    for (size_t i = 0; i < top.size() && i < 4; ++i) {
        std::snprintf(item, sizeof item, "%s%08X x%u", i ? ", " : "", top[i].first, top[i].second);
        out += item;
    }
    if (top.size() > 4 || other != 0) {
        std::snprintf(item, sizeof item, ", %u more values, %u pixels of others", static_cast<unsigned>(top.size() > 4 ? top.size() - 4 : 0), other);
        out += item;
    }
    return out;
}

// A color or depth buffer the GPU renders into.
// F2.5s: where an image lives in the image blocks (block ~0u: nowhere, or a permanent image).
struct ImageAlloc {
    uint32_t block = ~0u, offset = 0, size = 0;
};

inline uint32_t scaled_dim(uint32_t n, float scale) {
    const uint32_t v = static_cast<uint32_t>(std::floor(static_cast<double>(n) * static_cast<double>(scale) + 0.5));
    return std::max<uint32_t>(16u, v);
}
inline bool is_scalable_target(uint32_t width, uint32_t height, float scale) {
    if (std::fabs(scale - 1.0f) < 0.001f || width < 64) return false;
    return height == 720 || height == 368 || height == 192;
}

struct Target {
    uint32_t address = 0, format = 0, pitch = 0, height = 0, tile_mode = 0;
    uint32_t img_w = 0, img_h = 0; // P4b: actual GPU image dimensions (scaled)
    float scale = 1.0f;
    uint32_t base_reg = 0;      // F2.5j: address register value (swizzle included), for tiling the write-back
    bool depth = false;
    bool write_back = false;    // F2.5j: copied to guest memory after the GPU writes it (small colour targets)
    bool write_back_queued = false;
    uint32_t write_back_bytes = 0; // G147 c: its size if it can go back while the title reads it (cpu_read_targets)
    bool integer = false; // uint/sint colour (no blending)
    dk::Format f;
    DkImage image;
    uint64_t written = 0, overwritten = 0; // F2.4: stamps of the last GPU write (draw, clear) and CPU write
    uint64_t written_frame = 0, overwritten_frame = 0; // F2.5n: frames of those (for the diagnostic log)
    ImageAlloc mem;                 // F2.5s
    bool evicted = false;           // F2.5s: `image` freed (made again when the title renders into it again)
    uint32_t shadow_clear_gen = 0;  // S3-M: per-target shadow-off clear generation (1024x1024 and 512x512)
    mutable uint64_t used_frame = 0; // F2.5s: last frame it was rendered into or read
    // G147 b: copies of part of this depth buffer, for textures that read it at a smaller size (depth_part()). A copy
    // is a target outside targets_at_ (nothing renders into it or finds it by address); its `copied_written` is the
    // `written` of its source when it was last copied.
    std::vector<Target*> part_copies;
    bool part_copy = false;
    uint64_t copied_written = 0;
    uint64_t pending_copy_seq = 0; // G1: full_barrier_seq_ when last read/written by copy/upload
    uint32_t fxaa_descriptor = 0;  // G183 AA: image descriptor for present() FXAA
};

inline bool is_mem1_shadow_addr_dim(uint32_t address, uint32_t pitch, uint32_t height) {
    const bool in_mem1 = address >= layout::kMem1Base && (address - layout::kMem1Base) < layout::kMem1Size;
    return in_mem1 && ((pitch == 1024 && height == 1024) || (pitch == 512 && height == 512));
}

inline bool is_mem1_shadow_dim(const Target* t) {
    return t != nullptr && is_mem1_shadow_addr_dim(t->address, t->pitch, t->height);
}

// F2.4: one texture resource (the seven SQ_TEX_RESOURCE words; gpu/vulkan/textures.cpp).
struct TexResource {
    uint32_t dim, tile_mode, width, height, depth, format, base, mips, base_level, last_level, first_slice, last_slice;
    bool depth_tiles;
    uint32_t sel[4];
};

TexResource decode_resource(const uint32_t* w) {
    TexResource r{};
    r.dim = w[0] & 7;
    r.tile_mode = (w[0] >> 3) & 0xF;
    r.depth_tiles = (w[0] >> 7) & 1;
    r.width = ((w[0] >> 19) & 0x1FFF) + 1;
    r.height = (w[1] & 0x1FFF) + 1;
    r.depth = ((w[1] >> 13) & 0x1FFF) + 1;
    r.format = dk::texture_surface_format(w[1], w[4]);
    r.base = w[2] << 8;
    r.mips = w[3] << 8;
    for (int i = 0; i < 4; ++i) r.sel[i] = (w[4] >> (16 + 3 * i)) & 7;
    r.base_level = (w[4] >> 28) & 0xF;
    r.last_level = w[5] & 0xF;
    r.first_slice = (w[5] >> 4) & 0x1FFF;
    r.last_slice = (w[5] >> 17) & 0x1FFF;
    if (r.dim == gx2::kDim1D || r.dim == gx2::kDim1DArray) r.height = 1;
    if (r.dim == gx2::kDimCube) r.depth *= 6;
    if (r.dim == gx2::kDim1D || r.dim == gx2::kDim2D || r.dim == gx2::kDim2DMsaa) r.depth = 1;
    if (r.dim == gx2::kDim2DMsaa || r.dim == gx2::kDim2DMsaaArray) r.last_level = 0; // LAST_LEVEL holds the samples
    return r;
}

// The GX2 surface a resource describes, laid out as GX2 laid it out.
gx2::Surface surface_of(const TexResource& r) {
    gx2::Surface s{};
    s.dim = r.dim == gx2::kDim2DMsaa ? gx2::kDim2D : r.dim == gx2::kDim2DMsaaArray ? gx2::kDim2DArray : r.dim;
    s.width = r.width;
    s.height = r.height;
    s.depth = r.depth;
    s.mip_levels = r.last_level + 1;
    s.format = r.format;
    s.use = gx2::surface_use::kTexture | (r.depth_tiles ? gx2::surface_use::kDepthBuffer : 0);
    s.tile_mode = r.tile_mode;
    s.swizzle = gx2::is_macro_tiled(r.tile_mode) ? (r.base & 0x700) : 0;
    s.image = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
    s.mipmaps = gx2::is_macro_tiled(r.tile_mode) ? r.mips & ~0x700u : r.mips;
    gx2::calc_surface_size_and_alignment(s);
    return s;
}

DkImageType image_type(uint32_t dim) {
    switch (dim) {
    case gx2::kDim1D: return DkImageType_1D;
    case gx2::kDim3D: return DkImageType_3D;
    case gx2::kDimCube: return DkImageType_Cubemap;
    case gx2::kDim1DArray: return DkImageType_1DArray;
    case gx2::kDim2DArray: return DkImageType_2DArray;
    default: return DkImageType_2D;
    }
}

// Latte DST_SEL: X, Y, Z, W, 0, 1.
DkImageSwizzle swizzle_of(uint32_t sel) {
    switch (sel) {
    case 0: return DkImageSwizzle_Red;
    case 1: return DkImageSwizzle_Green;
    case 2: return DkImageSwizzle_Blue;
    case 3: return DkImageSwizzle_Alpha;
    case 4: return DkImageSwizzle_Zero;
    default: return DkImageSwizzle_One;
    }
}

struct Texture {
    std::array<uint32_t, 7> words{};
    uint32_t address = 0;        // P10: precomputed guest base address (swizzle stripped if macro-tiled)
    dk::Format f;
    DkImage image;
    bool made = false;           // `image` exists (loaded from memory or copied from a target)
    uint32_t levels = 1;         // of `image`
    uint32_t descriptor = 0;     // of `image` (0: none yet)
    uint32_t memory[2][2] = {};  // guest ranges: the image, the mipmaps
    bool dirty = true;           // the CPU wrote its memory since it was last checked
    bool loaded = false;         // `image` holds data from guest memory
    uint64_t hash = 0;
    uint8_t load_path = 0; // nx (S2-U): 0 not yet loaded, 1 the old path, 2 the fast one (fixed per texture: its hash)
    uint8_t direct_path = 0; // nx (S2-W): 0 not yet chosen, 1 scratch_ + memcpy, 2 straight into the upload memory
    const Target* alias = nullptr; // a render target sampled directly, through alias_descriptor
    uint32_t alias_descriptor = 0;
    DkImageFormat alias_format = DkImageFormat_None; // F2.5s: the view format of alias_descriptor
    bool alias_one_d = false; // G142 d: alias_descriptor is a 1D view
    const Target* copied_from = nullptr; // the target last copied into `image`, and when
    uint64_t copied_at = 0;
    uint64_t copied_frame = ~0ull; // build 6 (G135): the renderer frame of the last copy (TTT2_NX_FEEDBACK_COPY)
    uint64_t copied_ps = 0;        // G148 a: the PS of the draw that made that copy
    // b10 (G142): `image` holds blocks the GPU made (F2.5c) and guest memory hashed `gpu_hash` then. On the Wii U those
    // blocks are in memory; here memory keeps the untinted base. While memory is unchanged the image stays the truth,
    // also when its target is gone (evicted, or "overwritten" by a CPU cache invalidation that wrote nothing).
    bool gpu_made = false;
    bool gpu_orphan = false; // its target is gone and the image is kept (logged once per orphaning)
    uint64_t gpu_hash = 0;
    // F2.5d: what the last bind gave (descriptor and where it came from: TexPath), to count changes (flicker).
    bool level0_only = false; // F2.5e: its descriptor covers level 0 only
    uint32_t last_handle = 0;
    uint8_t last_path = 0;
    uint64_t last_frame = 0;
    ImageAlloc mem; // F2.5s: of `image`
    // F2.5s: descriptors of the targets it was sampled from in place (one per target and format, kept: rewriting one
    // could change draws already recorded).
    struct AliasView {
        const Target* target;
        DkImageFormat format;
        uint32_t descriptor;
        bool one_d = false; // G142 d: a 1D view of a one-texel-high 2D target
    };
    std::vector<AliasView> aliases;
    uint64_t pending_copy_seq = 0; // G1: full_barrier_seq_ when last written by copy/upload
    uint64_t last_bound_sub = 0;         // submission number when last bound for a draw
    uint64_t last_bound_barrier_seq = 0; // full_barrier_seq_ when last bound for a draw
};

// F2.5d: where a bound texture came from.
enum TexPath : uint8_t { kPathNone, kPathGrey, kPathAlias, kPathCopy, kPathBlocks, kPathMemory };
constexpr const char* kPathNames[] = {"none", "grey", "target in place", "copy of a target", "blocks from targets",
                                      "memory"};

struct Shader {
    DkShader shader;
    latte::TranslatedShader info;
    uint32_t dkc_offset = 0, dkc_size = 0; // its DKSH in shaders.dkc (F2.3f: loaded again for a check)
    uint64_t key = 0;                       // F2.3g: its GLSL key, registers and code size, for the replay report
    uint32_t gprs = 0, code_size = 0;
    uint32_t ubo_banks = 0; // F2.5b: banks read as uniform buffers (Dialect::kDekoUbo), bound per draw
};

class DkRenderer final : public Backend {
public:
    DkRenderer();
    const char* name() const override { return "deko3d (F2.4: textures from memory and from render targets)"; }
    void draw(const Registers& regs, const Draw& draw) override;
    void clear_color(const Registers&, const gx2::ColorBuffer& buffer, const float rgba[4]) override;
    void clear_depth_stencil(const Registers&, const gx2::DepthBuffer& buffer, uint32_t flags, float depth,
                             uint32_t stencil) override;
    void copy_surface(const gx2::Surface& src, uint32_t src_level, uint32_t src_slice, const gx2::Surface& dst,
                      uint32_t dst_level, uint32_t dst_slice) override;
    void resolve_color(const gx2::ColorBuffer& src, const gx2::Surface& dst, uint32_t dst_level,
                       uint32_t dst_slice) override;
    // F2.5m: target-to-target copy (copy engine for the same texel size, else the 2D engine); counts for the log.
    void copy_target_to(Target* from, Target* to, uint32_t width, uint32_t height, const char* what);
    uint32_t surface_copies_reported_ = 0;
    uint64_t surface_copies_ = 0, surface_copies_memory_ = 0, surface_copies_failed_ = 0, resolves_ = 0;
    void expand_depth(const gx2::DepthBuffer&) override {}
    void convert_depth(const gx2::DepthBuffer& src, const gx2::Surface& dst, uint32_t dst_level, uint32_t dst_slice) override;
    uint32_t depth_conversions_ = 0, depth_conversions_reported_ = 0; // F2.5l
    void copy_to_scan_buffer(const gx2::ColorBuffer& buffer, uint32_t scan_target) override;
    void invalidate(uint32_t address, uint32_t size, uint32_t coherency_flags) override;
    void cpu_wrote(uint32_t address, uint32_t size) override;
    void swap() override;
    uint64_t flush() override;
    void wait_for(uint64_t value) override;
    void sync() override { wait_for(flush()); }
    void retired(uint64_t value) override;

private:
    DkMemBlock make_block(uint32_t size, uint32_t flags, void* storage) {
        DkMemBlockMaker mm;
        dkMemBlockMakerDefaults(&mm, device_, size);
        mm.flags = flags;
        mm.storage = storage;
        return dkMemBlockCreate(&mm);
    }
    void begin_slot();
    void save_missing(const char* kind, uint64_t glsl, const std::string& text) {
        char path[128];
        std::snprintf(path, sizeof path, "%s/%s_%016llx.glsl", kMissingDir, kind, static_cast<unsigned long long>(glsl));
        if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(text.data(), 1, text.size(), f);
            std::fclose(f);
        }
    }
    DkCmdBuf cmd() {
        if (!recording_) begin_slot();
        return slots_[slot_].cmd;
    }
    // `size` bytes of the recording slot's arena (CPU-written, GPU-read), `align`ed; submits and moves to the
    // next slot when it is full (so anything bound before must be bound again: draws allocate first).
    uint8_t* arena(uint32_t size, uint32_t align, DkGpuAddr& gpu);

    // Images: a bump allocator over blocks of image memory (nothing is freed yet: eviction later).
    // F2.5s: blocks with lists of free ranges; `mem` (if given) records where the image went, for free_image().
    bool create_image(DkImage& image, DkImageFormat format, uint32_t width, uint32_t height, uint32_t flags,
                      ImageAlloc* mem = nullptr);
    bool create_image(DkImage& image, const DkImageLayoutMaker& lm, ImageAlloc* mem = nullptr);
    bool alloc_image(uint32_t size, uint32_t align, ImageAlloc& a);
    void free_image(ImageAlloc& a);
    struct ImageBlock {
        DkMemBlock mem = nullptr;
        uint32_t size = 0, live = 0;
        std::map<uint32_t, uint32_t> free; // offset -> size
        bool kept = false; // build 7: made at start (TTT2_NX_IMAGE_PREALLOC), not destroyed when empty
    };
    // Build 7 (G136): image blocks made at start. Making a 64 MiB block in a frame cost 18-23 ms (G136: frametrace
    // "image alloc" in the first frames of a fight); a fight grows to 4 blocks, Customize to 7, never freed.
    void prealloc_image_blocks();
    std::vector<ImageBlock> image_blocks_;
    uint64_t image_bytes_ = 0;      // all blocks
    uint64_t image_live_bytes_ = 0; // F2.5s: in images
    // F2.5s: frees the images (and their descriptors) of targets and textures unused for `min_age` frames, oldest
    // first, until `goal` bytes are in use (0: all of them). Counts for the heartbeat.
    void evict_images(uint64_t min_age, uint64_t goal);
    bool remake_target(Target& t);
    void clear_new_color_target(const Target& t, float r = 0.0f, float g = 0.0f, float b = 0.0f, float a = 0.0f);
    void clear_new_depth_target(const Target& t, float depth = 1.0f);
    void free_descriptor(uint32_t index) {
        if (index != 0) free_descriptors_.push_back(index);
    }
    std::vector<uint32_t> free_descriptors_;
    uint64_t evicted_targets_ = 0, evicted_textures_ = 0, evicted_bytes_ = 0, evictions_urgent_ = 0; // per heartbeat
    uint64_t freed_blocks_ = 0;
    bool evicting_ = false;

    Target* color_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg);
    Target* color_target(const gx2::ColorBuffer& b) {
        return color_target(view_address(b.surface, b.view_mip) >> 8, b.cb_color_size, b.cb_color_info);
    }
    Target* depth_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg);
    Target* depth_target(const gx2::DepthBuffer& b) {
        return depth_target(view_address(b.surface, b.view_mip) >> 8, b.db_depth_size, b.db_depth_info);
    }
    std::vector<std::unique_ptr<Target>> targets_;
    std::unordered_map<uint32_t, std::vector<Target*>> targets_at_; // F2.4: by address
    // S3-ZB (#6): targets by 64 KiB page of guest memory, for cpu_wrote (which scanned all of targets_ per range:
    // 532 targets x ~800 ranges = 2-6 ms per combat frame on the gpu thread, G123). Targets never leave targets_ and
    // their address and size never change, so entries are only added. TTT2_NX_TARGET_PAGES=0: the old scan.
    std::unordered_map<uint32_t, std::vector<Target*>> target_pages_;
    bool target_pages_on_ = true;
    void index_target_pages(Target* t) {
        const uint64_t t_end = uint64_t{t->address} + uint64_t{t->pitch} * t->height * t->f.bytes;
        for_pages(t->address, t_end, [&](uint32_t page) { target_pages_[page].push_back(t); });
    }
    uint64_t stamp_ = 0;                                            // F2.4: order of GPU and CPU writes

    // F2.4: textures and samplers. A texture comes from a render target at its address that the GPU wrote after the
    // CPU last wrote the memory (sampled in place when the sizes match, else copied), or from guest memory, detiled
    // by the CPU (gpu/tiling.cpp) and uploaded; it is checked again (hash) when the CPU wrote its memory.
    uint32_t texture_handle(const uint32_t words[7]);
    uint32_t resolve_texture(const uint32_t words[7]);
    Texture* tex_current_ = nullptr; // F2.5d: the texture resolve_texture() looked at (nullptr: none)
    // F2.5n: live draw diagnostic (host/switch/diag.h). Per draw, while its textures resolve: what they read.
    enum DiagReads : uint32_t {
        kReadsColorInPlace = 1, // a colour target sampled where it is
        kReadsCopied = 2,       // a colour target copied into the texture's image
        kReadsBlocks = 4,       // compressed levels copied from targets (F2.5c)
        kReadsDepth = 8,        // a depth target sampled where it is (convert_depth's destination too)
        kWouldReadTarget = 16,  // category 4: memory read instead of one of the first two
    };
    struct DiagSlot {
        uint8_t stage = 0, slot = 0, path = 0;
        uint32_t base = 0, width = 0, height = 0, format = 0;
        const Target* source = nullptr;
    };
    uint32_t diag_category_ = 0, diag_index_ = 0, diag_raw_ = 0;
    bool diag_group_ = false; // G153: category 8, PS #index to #index+9 (the debug menu's "group of 10")
    bool diag_memory_ = false;   // category 4, for the draw being resolved: colour targets not used, memory instead
    uint32_t diag_reads_ = 0;    // DiagReads of the draw being resolved
    DiagSlot diag_slots_[16];
    uint32_t diag_slot_count_ = 0;
    uint8_t diag_stage_ = 0;
    std::vector<uint64_t> diag_keys_;          // distinct PS keys seen in the category, in order (index = position + 1)
    std::vector<uint64_t> diag_key_draws_;     // their draws since the last heartbeat
    uint64_t diag_in_category_ = 0, diag_skipped_ = 0, diag_memory_draws_ = 0;
    bool diag_in(uint32_t reads, bool blends) const;
    void diag_log_draw(uint32_t index, const Registers& regs, uint64_t vs_key, uint64_t ps_key, uint32_t reads,
                       bool blends, const Target* color0, const Target* depth);
    void diag_poll();
    // F2.5p: category 7, index n: a PS with variants/ps_<key>_<n>.dksh on the SD runs that instead (same bindings:
    // nx/tools/shader_variants.py derives it from the PS's own GLSL). Loaded once, misses remembered.
    struct Variant {
        DkShader shader;
        std::vector<uint8_t> control;
    };
    std::unordered_map<uint64_t, std::unique_ptr<Variant>> variants_; // (key ^ n << 56) -> variant or null
    uint64_t variant_draws_ = 0;
    const DkShader* variant(const Shader& s, uint32_t n);
    // F2.5o: ZL + R3 + D-pad left (A before F2.5p): the frame's render targets, raw, to logs/dumps/.
    uint32_t dump_seen_ = 0, dumps_done_ = 0;
    // G132: only with [dev] TTT2_NX_DUMP=1. G131: an accidental press (left next to down, the trace's stop) put the queue
    // in error state (the copy gave a file of zeros) and the next submission aborted the process.
    bool dump_on_ = false;
    void dump_targets();
    // F2.5n: what convert_depth did, per heartbeat.
    uint64_t conv_calls_ = 0, conv_copied_ = 0, conv_no_source_ = 0, conv_same_ = 0, conv_empty_ = 0;
    // G147 b: a depth buffer read as a smaller texture gets its part copied (TTT2_NX_DEPTH_PART=0: the whole buffer
    // sampled in place, as before), and new depth buffers start cleared to 1.0.
    bool depth_part_on_ = true;
    uint64_t depth_part_binds_ = 0, depth_part_copies_ = 0; // per heartbeat
    uint32_t depth_parts_reported_ = 0;
    const Target* depth_part(const Target* d, uint32_t width, uint32_t height);
    uint64_t tex_flips_ = 0, tex_flips_reported_ = 0, frame_number_ = 0;
    bool load_texture(Texture& t, const TexResource& r);
    bool make_texture_image(Texture& t, const TexResource& r);
    bool blocks_from_targets(Texture& t, const TexResource& r, const Target* level0);
    uint32_t write_image_descriptor(const DkImageView& view);
    uint32_t sampler_index(const uint32_t words[3], const float border[4], bool compare);
    const Target* newest_target(uint32_t address, bool depth) const;
    void mark_textures_dirty(uint32_t address, uint64_t end);
    void note_target_read(const Target* t);
    std::unordered_map<uint64_t, std::unique_ptr<Texture>> textures_;
    std::unordered_map<uint32_t, std::vector<Texture*>> texture_pages_;
    std::unordered_map<uint64_t, uint32_t> samplers_;
    uint32_t image_descriptors_ = 1, sampler_descriptors_ = 2;
    bool descriptors_written_ = false; // since the last descriptor cache invalidation
    bool uploads_pending_ = false;     // copies into textures since the last barrier
    bool lazy_barrier_ = false;        // G1: defer DkBarrier_Full until a draw/copy/clear touches the image
    bool smart_tex_barrier_ = true;    // skip DkBarrier_Full when overwriting an idle texture (TTT2_NX_SMART_TEX_BARRIER)
    uint64_t full_barrier_seq_ = 1;    // G1: incremented on every DkBarrier_Full
    void mark_copy(const Target* t) {
        if (t != nullptr) const_cast<Target*>(t)->pending_copy_seq = full_barrier_seq_;
    }
    void mark_copy(const Texture* t) {
        if (t != nullptr) const_cast<Texture*>(t)->pending_copy_seq = full_barrier_seq_;
    }
    void flush_pending_copy(DkCmdBuf cb, const Target* t, uint32_t line = __builtin_LINE()) {
        if (lazy_barrier_ && t != nullptr && t->pending_copy_seq == full_barrier_seq_)
            nx_barrier(cb, DkBarrier_Full, DkInvalidateFlags_Image, line);
    }
    void flush_pending_copy(DkCmdBuf cb, const Texture* t, uint32_t line = __builtin_LINE()) {
        if (lazy_barrier_ && t != nullptr && t->pending_copy_seq == full_barrier_seq_)
            nx_barrier(cb, DkBarrier_Full, DkInvalidateFlags_Image, line);
    }
    uint64_t image_barrier_at_ = 0;    // stamp of the last barrier before sampling what was rendered
    bool image_barrier_needed_ = false;
    std::vector<uint8_t> scratch_;     // a level detiled, before it goes to the GPU
    uint64_t tex_loads_ = 0, tex_load_bytes_ = 0, tex_checks_ = 0, tex_aliases_ = 0, tex_copies_ = 0, tex_null_ = 0;
    // Build 6 (G135): TTT2_NX_FEEDBACK_COPY. A draw that samples the colour target it renders to, through a
    // texture of another size than the target (the title's dynamic resolution: a 720-wide view of an 800-wide
    // target), had the target copied into the texture again before every draw, each with a full barrier
    // (G134: 49 copies and barriers of 0xF51C3800 per frame, 10-13 ms of GPU). "once" (default): copied once
    // per frame while the target is the draw's own; "draw": as before.
    bool feedback_once_ = true;
    // G148 a: "ps" (default): the copy is kept only for draws with the PS of the draw that made it (G134's batch of
    // 49 draws of one PS stays one copy); a draw of another PS over the same target (the hit's shock wave, b14) gets a
    // fresh copy. Before, "once" gave it a copy from before the frame's other effects: dark rings, the partner's
    // image over a fighter (b10-5, b14-1). TTT2_NX_FEEDBACK_COPY=once: as G135.
    bool feedback_same_ps_ = true;
    uint64_t draw_ps_key_ = 0;
    std::vector<uint64_t> paint_draw_keys_; // G148 c
    bool paint_log_pending_ = false;        // G149 a: log the textures of this draw once they resolve
    const Target* const* draw_colors_ = nullptr; // the current draw's colour targets (while its textures resolve)
    uint32_t draw_color_count_ = 0;
    uint64_t feedback_skips_ = 0;
    uint64_t tex_bound_ = 0, tex_barriers_ = 0;
    bool blocks_from_targets_on_ = true; // [dev] TTT2_NX_BLOCKS=0 turns F2.5c off (A/B)
    bool blocks_one_level_ = true;       // F2.5e: those textures are sampled at level 0 only (levels 1+ showed noise: flicker); [dev] TTT2_NX_BLOCKS_LEVEL0=0 samples all levels
    uint64_t tex_block_copies_ = 0;  // F2.5c: compressed textures copied from targets
    bool keep_gpu_tex_ = true; // b10 (G142): [dev] TTT2_NX_KEEP_GPU_TEX=0 reloads GPU-made textures from memory when their target is gone (as before)
    uint64_t gpu_kept_binds_ = 0, gpu_kept_checks_ = 0, gpu_changed_ = 0, gpu_orphaned_ = 0, gpu_orphans_reported_ = 0; // b10, per heartbeat (reported: all)
    bool keep_gpu_texture(Texture& t, const TexResource& r);
    // G142 b (scbl-nx C1): Maxwell's tiled cache (binning), [dev] TTT2_NX_TILED_CACHE=1 (TTT2_NX_TILE_SIZE=WxH or N,
    // powers of two 16-16384; deko3d's default 128x128). Flushed before every barrier, so binned work is done before
    // the barrier orders it (deko3d flushes it itself only at fences and reports). Not verified on hardware by scbl-nx.
    bool tiled_cache_ = false;
    bool target_1d_ = true; // G142 d: [dev] TTT2_NX_TARGET_1D=0
    uint64_t tex_1d_targets_ = 0; // G142 d: binds of 1D views of targets (all session)
    uint32_t tile_w_ = 128, tile_h_ = 128;
    // G142 c (scbl-nx C2): depth buffers with DkImageFlags_HwCompression. G143: on by default (b10-4: GPU busy in
    // Riverside 9.25 ms against 9.52 off, no visual fault seen); [dev] TTT2_NX_DEPTH_COMPRESSION=0 turns it off.
    bool depth_compression_ = true;
    // G157 (renut-nx 2.20): [dev] TTT2_NX_DEPTH_NOOP=1 turns the depth test off when it compares ALWAYS and does not
    // write (it passes every fragment and changes nothing): no depth reads for those draws. Counted per heartbeat.
    bool depth_noop_ = false;
    uint64_t depth_noop_draws_ = 0;
    // G157: barriers recorded per heartbeat by kind, the full ones also by the line that asked for them
    // ([dev] TTT2_NX_BARRIER_COUNT=0: no log line).
    bool barrier_count_ = true;
    uint64_t barriers_full_ = 0, barriers_fragments_ = 0, barriers_other_ = 0;
    struct BarrierSite {
        uint32_t line = 0;
        uint64_t count = 0;
    };
    BarrierSite barrier_sites_[24];
    void nx_barrier(DkCmdBuf cb, DkBarrier mode, uint32_t invalidate, uint32_t line = __builtin_LINE()) {
        if (tiled_cache_ && mode != DkBarrier_None) dkCmdBufTiledCacheOp(cb, DkTiledCacheOp_Flush);
        dkCmdBufBarrier(cb, mode, invalidate);
        if (mode == DkBarrier_Full) {
            ++full_barrier_seq_;
            ++barriers_full_;
            for (BarrierSite& site : barrier_sites_) {
                if (site.line == line || site.line == 0) {
                    site.line = line;
                    ++site.count;
                    break;
                }
            }
        } else if (mode == DkBarrier_Fragments) {
            ++barriers_fragments_;
        } else if (mode != DkBarrier_None) {
            ++barriers_other_;
        }
    }
    uint64_t tex_level_copies_ = 0;  // F2.5h: uncompressed textures with levels 1+ or a base level copied from targets
    // F2.5c: the last draws and block copies recorded, written out when the GPU faults (page faults gave only an address).
    struct RingEntry {
        uint64_t submission = 0;                  // value the slot was going to get
        uint64_t vs = 0, ps = 0;                  // GLSL keys (0: a block copy)
        uint32_t target = 0, count = 0;
        uint32_t banks[2][2] = {};                // per stage: banks read as UBO (bitmask), unused
        uint64_t bank_addr[2][8] = {};            // GPU addresses bound to banks 0-7 (0: none)
        uint32_t bank_size[2][8] = {};
        uint32_t texture_address = 0, texture_level = 0; // block copies
        uint64_t copy_gpu = 0;
        uint32_t copy_bytes = 0;
    };
    static constexpr uint32_t kRing = 512;
    RingEntry ring_[kRing];
    uint32_t ring_next_ = 0;
    RingEntry& ring_push() { RingEntry& e = ring_[ring_next_++ % kRing]; e = RingEntry{}; e.submission = submitted_ + 1; return e; }
    void ring_dump();
    friend void ring_dump_of(void* renderer);
    // F2.5i: the draws that compress a texture level (colour target R16G16B16A16 for BC1 or R32G32B32A32 for BC3; the
    // levels 1+ they make show noise, F2.5e-h). After each of the first kBlockProbes the GPU copies the PS's bank 4 and
    // the VS's bank 2 (their first 256 bytes, as the GPU reads them then) and the target it wrote to block_probe_mem_;
    // when the submission is done, the log gets them beside what the CPU had when the draw was recorded, and the target
    // goes to logs/blocks/ as raw blocks (decoded on the PC). [dev] TTT2_NX_BLOCK_PROBE=0 turns it off. No change to
    // what is drawn.
    struct BlockProbe {
        uint64_t submission = 0, frame = 0, ps = 0;
        uint32_t index = 0, at = 0, bytes = 0;
        uint32_t target = 0, pitch = 0, height = 0, format = 0;
        uint32_t ps_bank = 0, vs_bank = 0, ps_bank_size = 0, vs_bank_size = 0; // guest addresses and sizes (0: none)
        uint32_t ps_cpu[4] = {}, vs_cpu[16] = {}; // PS bank 4 vec4 0, VS bank 2 vec4s 8-11 (raw words, at record)
        uint32_t tex0[7] = {};                    // the PS's texture 0 resource words
        DkViewport vp{};
        DkScissor sc{};
    };
    bool block_probe_on_ = true;
    DkMemBlock block_probe_mem_ = nullptr; // CpuCached|GpuCached
    uint32_t block_probe_used_ = 0, block_probes_made_ = 0;
    std::vector<BlockProbe> block_probes_; // recorded, not yet read back
    void block_probe(DkCmdBuf c, const Target& t, const Registers& regs, const latte::abi::DrawConstants& dc,
                     const DkViewport& vp, const DkScissor& sc, uint64_t ps);
    void block_probe_harvest();
    // F2.5k: the copies of block levels from targets into compressed textures (blocks_from_targets), checked. After
    // each of the first kMipChecks level copies the GPU copies the source target and the texture's level (as blocks) to
    // mip_check_mem_; when the submission is done, the log says whether they are the same (the targets the GPU drew
    // are right, prueba S; the mips sampled from the textures are not, F2.5e-h). [dev] TTT2_NX_MIP_CHECK=0 turns it
    // off. No change to what is drawn.
    struct MipCheck {
        uint64_t submission = 0, frame = 0;
        uint32_t index = 0, at = 0, bytes = 0, block = 0, level = 0, cw = 0, ch = 0;
        uint32_t texture = 0, width = 0, height = 0, tex_format = 0;
        uint32_t target = 0, pitch = 0, theight = 0, format = 0;
    };
    bool mip_check_on_ = false; // S2-X: off unless TTT2_NX_MIP_CHECK=1 or TTT2_NX_TEX_REPORTS=1
    DkMemBlock mip_check_mem_ = nullptr; // CpuCached|GpuCached
    uint32_t mip_check_used_ = 0, mip_checks_made_ = 0, mip_checks_bad_ = 0, mip_check_files_ = 0;
    std::vector<MipCheck> mip_checks_; // recorded, not yet read back
    void mip_check(DkCmdBuf c, const Target& src, const Texture& t, const TexResource& r, uint32_t level, uint32_t cw,
                   uint32_t ch, const DkImageRect& texels);
    void mip_check_harvest();
    // F2.5j: write-back of small colour targets, as gpu/vulkan/targets.cpp: queued when a draw or clear writes one,
    // copied by the GPU to a staging buffer at the end of the submission, tiled into guest memory by the retirement
    // thread once the submission finished. [dev] TTT2_NX_WRITE_BACK=0 turns it off (A/B).
    struct WriteBack {
        uint64_t value;
        uint32_t staging, address, base_reg, tile_mode, bpp, pitch, height;
        bool big = false; // G147 c: a cpu_read_mem_ buffer
    };
    bool write_back_on_ = true;
    bool skip_stream_out_ = false; // 19-nov: TTT2_NX_SKIP_SO=1 skips stream-out draws (Ryujinx crash A/B)
    // G159 (C5): draws that cannot write anything (no colour target with a write mask, depth neither written nor with
    // stencil, no stream-out; or rasterizer discard without stream-out). No occlusion queries are emulated, so they
    // have no effect. Counted always; skipped with TTT2_NX_SKIP_INERT=1 (debug menu, live). sasrt-nx: 1.85 ms a frame.
    bool skip_inert_ = false;
    uint64_t inert_draws_ = 0, inert_skipped_ = 0;
    gpu::CopySurfaceStats copy_stats_prev_{}; // G159 (C1): the last heartbeat's totals
    bool alpha_test8_ = true; // G153 f: alpha test compared at 8 bits (dc.pad bit 0; TTT2_NX_ALPHA8=0: as the float)
    DkMemBlock write_back_mem_ = nullptr; // CpuCached|GpuCached, kWriteBackStaging buffers of kWriteBackBytes
    std::vector<Target*> write_back_targets_; // written since the last submission (gpu thread)
    std::mutex write_back_mutex_;             // the members below: the retirement thread uses them too
    std::deque<WriteBack> write_backs_;
    std::vector<uint32_t> write_back_free_;
    uint64_t write_backs_done_ = 0, write_backs_skipped_ = 0, write_backs_copied_ = 0; // per heartbeat
    uint32_t write_backs_reported_ = 0;
    // G147 c: PAINT's strokes (targets up to kCpuReadBytes) go back while gpu::cpu_read_targets() says the title reads
    // them, and are made without compression ([dev] TTT2_NX_PAINT_WRITE_BACK=0: neither, as before).
    bool paint_write_back_ = true;
    DkMemBlock cpu_read_mem_ = nullptr; // CpuCached|GpuCached, kCpuReadStaging buffers of kCpuReadBytes
    std::vector<uint32_t> cpu_read_free_;
    uint32_t cpu_read_reported_ = 0;
    bool cpu_readable(const Target& t) const {
        return paint_write_back_ && t.write_back_bytes != 0 && t.write_back_bytes <= kCpuReadBytes;
    }
    void note_written(Target* t) {
        if (t->write_back_queued || !write_back_on_) return;
        if (!t->write_back && !(cpu_readable(*t) && t->write_back_bytes <= cpu_read_targets())) return;
        t->write_back_queued = true;
        write_back_targets_.push_back(t);
    }
    void copy_write_backs(DkCmdBuf c, uint64_t value);
    // F2.5j diagnostic: [dev] TTT2_NX_TEX_LEVEL0=1 samples every texture at its base level only (flicker bisection).
    bool tex_level0_all_ = false;
    uint32_t tex_reported_ = 0, tex_blocks_reported_ = 0, tex_levels_reported_ = 0;
    bool tex_reports_ = false; // S2-X: [dev] TTT2_NX_TEX_REPORTS=1 writes the texture, block and level reports again
    double tex_load_seconds_ = 0, tex_check_seconds_ = 0;
    // nx (S2-U): [dev] TTT2_NX_TEXFAST=0 old path, 1 fast (default), ab: every other new texture (an A/B in one
    // session); TTT2_NX_TEXFAST_CHECK=1 also detiles the old way and compares. Per path (old, fast): textures, bytes
    // hashed and seconds, bytes loaded and seconds; per heartbeat.
    uint32_t texfast_mode_ = 1, texfast_next_ = 0;
    bool texfast_check_ = false;
    uint64_t tf_n_[2] = {}, tf_hash_bytes_[2] = {}, tf_load_bytes_[2] = {}, tf_checked_ = 0, tf_bad_ = 0;
    double tf_hash_s_[2] = {}, tf_load_s_[2] = {};
    // nx (S2-W): [dev] TTT2_NX_TEXDIRECT=1 (default, as S2-U) the fast path detiles straight into the upload memory
    // (CpuUncached), 0 into scratch_ (cached) and one memcpy, ab: every other new texture. Per way (scratch, direct):
    // textures, levels, bytes, and seconds in the level setup (surface_info, TiledLevel, staging alloc), the detile
    // and the memcpy; per heartbeat, cumulative.
    uint32_t texdirect_mode_ = 1, texdirect_next_ = 0;
    uint64_t td_n_[2] = {}, td_levels_[2] = {}, td_bytes_[2] = {};
    double td_prep_s_[2] = {}, td_detile_s_[2] = {}, td_copy_s_[2] = {};

    // Shaders (F2.3a).
    void load_dkc();
    const latte::Program* program(uint32_t address, uint32_t size, uint64_t& hash);
    const Shader* shader(latte::Stage stage, uint32_t address, uint32_t size, uint32_t fetch_address, uint32_t fetch_size,
                         const latte::ShaderEnvironment& env);
    const Shader* shader_translate(latte::Stage stage, const latte::Program* p, const latte::Program* fetch, uint64_t program_hash,
                                   const latte::ShaderEnvironment& env, uint64_t key);
    latte::abi::Buffer buffer_descriptor(uint32_t address, uint32_t size, uint32_t stride) const;
    std::vector<uint8_t> dkc_;
    std::vector<deko_abi::DkcEntry> dkc_index_;
    DkMemBlock code_ = nullptr;
    uint32_t code_used_ = 0;
    struct ProgramEntry {
        uint64_t hash;
        latte::Program program;
        bool ok;
        bool dirty = false; // G197: the CPU wrote over it since it was decoded (hashed again at the next use)
    };
    std::unordered_map<uint64_t, ProgramEntry> programs_;              // by address/size
    // G197: the programs on each texture page (Vulkan's program_pages_): the game loads new shaders over old ones
    // (Arcade, next stage) and a decode kept by address alone drew the old program with the new fetch shader.
    std::unordered_map<uint32_t, std::vector<uint64_t>> program_pages_;
    uint64_t programs_redecoded_ = 0, programs_rehashed_same_ = 0;
    void mark_programs_dirty(uint32_t address, uint64_t end);
    std::unordered_map<uint64_t, const Shader*> shaders_;             // by programs + environment (null: failed)
    std::unordered_map<uint64_t, std::unique_ptr<Shader>> modules_;   // by GLSL key
    uint64_t missing_shaders_ = 0;
    // S2-S: the translation reads env.textures only for the slots it samples (texture_mask), so draws that differ only
    // in unsampled slots share a shader. By programs (program + fetch hash): their texture_mask; by programs + the
    // environment with the unsampled slots at their default: the shader. [dev] TTT2_NX_SHADERCHECK=1 translates anyway
    // and compares.
    std::unordered_map<uint64_t, uint32_t> shader_tex_masks_;
    std::unordered_map<uint64_t, const Shader*> shaders_masked_;
    bool shader_check_ = false;
    uint64_t masked_hits_ = 0, masked_checked_ = 0, masked_bad_ = 0;
    // With SHADERCHECK: when a translation gives a module already loaded, which parts of the environment differ from
    // the first one of its programs (counts by field, the whole run).
    bool translate_reused_ = false;
    std::unordered_map<uint64_t, latte::ShaderEnvironment> first_env_;
    uint64_t reused_ = 0, env_diff_[16] = {};
    // S2-T: the translations remembered between sessions (G59: what is left of the stutters is the first translation of
    // a shader: a stage's first frame 80 ms, 30 of them its 6 shaders). In sdmc:/switch/ttt2-nx/shadercache.bin, by
    // S2-S's reduced key (programs + the environment with unsampled slots defaulted and the VS->PS links): the GLSL key
    // of its module in shaders.dkc and what the renderer reads of the translation (TranslatedShader without the text).
    // A hit loads the module (or takes the loaded one) without translating. The file starts with a tag of the translator
    // (translate.cpp's build time, kPersistVersion, the dialect): another one starts it again. Appended by a thread of
    // its own at each heartbeat. [dev] TTT2_NX_SHADERCACHE=0 turns it off; with TTT2_NX_SHADERCHECK=1 a hit is
    // translated anyway and compared.
    using PersistEntry = latte::cache::PersistEntry; // (G172: latte/shader_cache.h, shared with cafe-shader build)
    std::unordered_map<uint64_t, PersistEntry> persist_;
    std::vector<PersistEntry> persist_pending_;
    bool persist_on_ = true, persist_fresh_ = false;
    uint64_t persist_tag_ = 0;
    uint64_t persist_hits_ = 0, persist_loads_ = 0, persist_fallbacks_ = 0, persist_written_ = 0, persist_checked_ = 0,
             persist_bad_ = 0;
    size_t persist_read_ = 0;
    void load_persist();
    void flush_persist();
    // B1 (G172): shaderrec/ (latte/shader_cache.h), each reduced key the console meets with its programs, so the user's
    // PC builds shaders.dkc and shadercache.bin from the user's own game (nx/tools/user_shaders.sh; nothing derived from
    // the game is distributed). [dev] TTT2_NX_SHADERREC: 1 (default) what this console translates (new to S2-T, or
    // missing from shaders.dkc), 2 the S2-T hits as well (a harvest with the cache already full), 0 off. Written by the SD
    // writer at each heartbeat: a program once (p_<hash>.bin), then the records (draws.bin).
    struct RecProgram {
        uint64_t hash;
        std::vector<uint8_t> bytes;
    };
    uint32_t rec_mode_ = 1;
    std::unordered_set<uint64_t> rec_keys_, rec_programs_;
    std::vector<latte::cache::DrawRecord> rec_pending_;
    std::vector<RecProgram> rec_pending_programs_;
    uint64_t rec_written_ = 0, rec_programs_written_ = 0, rec_failed_ = 0;
    bool last_translated_ = false; // shader_translate's last call translated (texture mask below): a missing one is kept too
    uint32_t last_texture_mask_ = 0;
    void init_records();
    void record_shader(const latte::ShaderEnvironment& env, uint64_t mkey, uint32_t texture_mask, uint32_t address,
                       uint32_t size, uint64_t hash, uint32_t fetch_address, uint32_t fetch_size, uint64_t fetch_hash,
                       bool has_fetch);
    void flush_records();
    const Shader* shader_from_persist(const PersistEntry& e);
    const Shader* load_module(uint64_t glsl, const deko_abi::DkcEntry& found, latte::TranslatedShader&& info, bool ubo,
                              uint32_t& code);
    // G204: shaders compiled on the console. add_dkc appends a DKSH to dkc_ (same offsets as shaders.dkc's, so the
    // code reload of F2.3f works too) and puts it in dkc_index_; compile_missing compiles a shader shaders.dkc lacks,
    // waiting for it, and keeps it in shaders-local/.
    std::optional<deko_abi::DkcEntry> add_dkc(uint64_t key, const uint8_t* dksh, size_t size);
    void load_local_shaders();
    std::optional<deko_abi::DkcEntry> compile_missing(latte::Stage stage, const char* kind, uint64_t glsl, const std::string& text);
    uint64_t compiled_here_ = 0, compile_failed_ = 0, local_loaded_ = 0;
    double compile_ms_ = 0, compile_max_ms_ = 0;
    void keep_local(const char* kind, uint64_t glsl, std::vector<uint8_t>&& dksh);
    // G207: compiled in the background (deko_compiler::background()). compile_pending_: shader key -> GLSL key of the
    // shaders whose draws are skipped until their GLSL is compiled (not in shaders_, so they are looked up again);
    // compile_inflight_: GLSL keys queued; compile_bad_: GLSL keys uam rejected (skipped for good, as before).
    // collect_compiled() takes the finished ones (each frame while some are queued).
    std::unordered_map<uint64_t, uint64_t> compile_pending_;
    std::unordered_set<uint64_t> compile_inflight_, compile_bad_;
    uint64_t compile_skipped_draws_ = 0; // shader lookups answered "still compiling" (each skips a draw)
    void collect_compiled();
    // F2.5b: uniform blocks read as uniform buffers over guest memory (Dialect::kDekoUbo), unless
    // [dev] TTT2_NX_KC_UBO=0; a shader without that variant in shaders.dkc uses its storage-buffer one.
    bool kc_ubo_ = true;
    uint64_t ubo_shaders_ = 0, ubo_fallbacks_ = 0;
    DkMemBlock zeros_ = nullptr; // zeros: the uniform buffer of a bank with no block

    // The grey texture every slot gets for now, and its samplers (plain, depth compare).
    DkImage null_image_;
    DkMemBlock descriptors_ = nullptr;
    bool flip_face_ = false, flip_viewport_ = false;
    bool stream_out_pending_ = false; // a draw wrote stream-out since the last barrier

    DkDevice device_ = nullptr;
    DkQueue queue_ = nullptr;
    struct TimingMark { // F2.3i: a timestamp and the segment it opens
        uint64_t label;
        uint32_t draws;
        uint32_t color_format, depth_format;
        const Shader* vs = nullptr; // F2.3j (TTT2_NX_GPU_TIMING=2): the draw it opens
        const Shader* ps = nullptr;
    };
    struct WatchDraw { // build 5 (G134): a draw into TTT2_NX_SEG_WATCH's target
        uint64_t vs, ps;
        uint32_t count, instances, prim, depth_control, blend, ntex;
        uint32_t tex[4], tex_size[4], tex_format[4], tex_source[4];
        uint8_t tex_path[4];
    };
    struct Slot {
        DkMemBlock memory = nullptr;
        DkCmdBuf cmd = nullptr;
        DkMemBlock arena = nullptr;
        uint32_t arena_used = 0;
        uint64_t value = 0; // the submission that last used it
        std::vector<DkMemBlock> garbage; // F2.4: upload blocks its commands read, freed when the slot is reused
        std::vector<TimingMark> marks; // F2.3i
        std::vector<WatchDraw> watch; // build 5: the draws into TTT2_NX_SEG_WATCH's target
        uint32_t watch_more = 0;             // ... past the ones kept
    };
    Slot slots_[kSlots];
    uint32_t slot_ = 0;
    bool recording_ = false;
    std::mutex fence_mutex_;
    DkFence fences_[kFences] = {};
    uint64_t submitted_ = 0;               // value of the last submission (command processor thread)
    std::atomic<uint64_t> completed_{0};   // highest value known finished
    DkMemBlock mem2_ = nullptr, mem1_ = nullptr; // guest memory for the GPU (plan A)

    // F2.3c diagnostics (TTT2_NX_GPU_CHECK): what the GPU sees, read back every heartbeat.
    bool gpu_check_ = false;
    DkMemBlock readback_ = nullptr;          // CpuCached|GpuCached: the GPU writes, the CPU reads
    latte::abi::Buffer check_ranges_[2] = {}; // the last draw's vertex buffer 0 and VS constant buffer 0
    uint32_t frame_dumps_ = 0;
    uint32_t source_rows_ = 0; // rows of scan_source_ in the last readback
    void guest_check(const char* what, const latte::abi::Buffer& b, uint32_t slot);

    // F2.3e: the draw self-test (with TTT2_NX_GPU_CHECK), and TTT2_NX_INVALIDATE.
    bool load_embedded(DkShader& s, const uint8_t* dksh, uint32_t size);
    static void set_viewport(DkCmdBuf c, DkViewport vp);
    void self_test();
    void self_test_draw(bool guest);
    void mark_selftest_readback(uint32_t images);
    void replay(DkCmdBuf c, const DkRasterizerState& rs, DkPrimitive prim, bool indexed, uint32_t count,
                uint32_t instances, const Target* depth, const DkDepthStencilState& ds, const DkScissor& sc, bool before,
                const DkShader* vs, const DkShader* ps, uint32_t slot, bool invalidate);
    bool reload_fresh(const Shader& s, DkShader& out);
    bool replay_fresh_ = false;
    uint32_t replay_fresh_count_ = 0;
    DkShader fresh_vs_[kMaxFrameDumps], fresh_ps_[kMaxFrameDumps]; // (kept: bound in recorded command buffers)
    void replay_report();
    bool selftest_ok_ = false;
    DkShader st_tri_vs_, st_solid_fs_, st_guest_vs_, st_guest_fs_, st_probe_vs_, st_tex_fs_;
    DkShader fxaa_fs_{};
    bool fxaa_ready_ = false;
    DkShader gsr1_fs_{};
    bool gsr1_ready_ = false;
    uint32_t fxaa_sampler_ = 0;
    // F2.3g (g): what the CPU expects the probe to read (same layout as st_probe_vs.glsl), from the replayed draw.
    uint32_t probe_cpu_[kProbeVec4s * 4] = {};
    bool probe_ran_ = false;
    void probe_expect(const latte::abi::DrawConstants& dc);
    DkImage st_image_;
    bool replay_armed_ = false, replay_done_ = false;
    std::string replay_info_;
    uint32_t replay_dumps_ = 0;
    bool invalidate_ = false, code_loaded_ = false;
    uint64_t invalidations_ = 0;

    // F2.3i: GPU timing (TTT2_NX_GPU_TIMING).
    bool timing_ = false;
    uint32_t timing_level_ = 0, timing_marks_ = kTimingMarks; // F2.3j: 2 marks every draw
    DkMemBlock timing_block_ = nullptr;   // CpuUncached|GpuCached: timing_marks_ marks per slot
    uint64_t timing_label_ = ~0ull;       // the open segment of the recording slot
    uint64_t timing_last_end_ = 0;        // GPU timestamp at the end of the last submission read
    uint64_t timing_first_ = 0, timing_last_ = 0, timing_busy_ = 0, timing_idle_ = 0, timing_submissions_ = 0;
    struct TimingSum {
        uint64_t ticks = 0, draws = 0, segments = 0;
        uint32_t color_format = 0, depth_format = 0;
    };
    std::unordered_map<uint64_t, TimingSum> timing_sums_;
    struct PairSum { // F2.3j: by shader pair
        uint64_t ticks = 0, draws = 0, fragments = 0, vertices = 0, label = 0;
        const Shader* vs = nullptr;
        const Shader* ps = nullptr;
    };
    std::unordered_map<uint64_t, PairSum> timing_pairs_;
    // F2.3j (TTT2_NX_KICK_DRAWS): submit every kick_draws_ draws within a slot.
    uint32_t kick_draws_ = 0, since_kick_ = 0;
    uint64_t kicks_ = 0;
    void kick();
    void timing_mark(DkCmdBuf c, uint64_t label, uint32_t color_format = 0, uint32_t depth_format = 0,
                     const Shader* vs = nullptr, const Shader* ps = nullptr);
    void timing_harvest(uint32_t index);
    void timing_report(double frames, double seconds);
    // Build 5 (G134): [dev] TTT2_NX_SEG_WATCH=<target address>[:ms] (with TTT2_NX_GPU_TIMING=1). When a submission's
    // segments into that target take more than `ms` (5) of GPU time, its draws there are reported (shader pair, draws,
    // vertices, depth and blend state, the PS's textures), and the next submission under 1 ms after it for
    // comparison; 16 of each at most.
    uint32_t seg_watch_ = 0;
    double seg_watch_ms_ = 5.0;
    uint32_t seg_watch_heavy_ = 0, seg_watch_light_ = 0;
    bool seg_watch_want_light_ = false;
    bool watching_ = false; // the current draw goes into the watched target
    uint32_t watch_ntex_ = 0;
    struct WatchTex {
        uint32_t base, width, height, format, source;
        uint8_t path;
    } watch_tex_[4] = {};
    void seg_watch_report(const Slot& s, double ms, uint32_t segments, bool heavy);

    // Presentation and scan-out.
    void present(bool check);
    bool present_ = true;
    DkMemBlock fb_memory_ = nullptr;
    DkImage fb_[3];
    DkSwapchain swapchain_ = nullptr;
    DkImage scan_;              // the TV scan buffer: the last frame the title copied to it
    bool scan_made_ = false, scan_valid_ = false;
    Target* scan_source_ = nullptr; // the target last copied to the scan buffer (F2.3d check)
    DkImageRect scan_src_rect_{};   // P12: direct blit source rect for single-pass present
    bool scan_direct_ = false;      // P12: true when present() blits directly from scan_source_ to swapchain
    uint64_t presented_ = 0;
    double acquire_seconds_ = 0, present_seconds_ = 0;

    // Statistics, every ten seconds.
    std::chrono::steady_clock::time_point window_start_ = std::chrono::steady_clock::now();
    uint64_t frames_ = 0, draws_ = 0, drawn_ = 0, clears_ = 0, copies_ = 0, flushes_ = 0, scan_copies_ = 0;
    // S3-AC (build 2, #8): flush() with nothing recorded since the last one (and no write-back to copy) returns the last
    // value instead of submitting an empty list: that value already covers all the work before it (the queue runs in
    // order). Counted either way. [dev] TTT2_NX_SKIP_EMPTY_FLUSH=0: submitted as before.
    uint64_t empty_flushes_ = 0;
    bool skip_empty_flush_ = true;
    uint64_t skipped_shader_ = 0, skipped_other_ = 0;
    double flush_seconds_ = 0, slot_wait_seconds_ = 0, draw_seconds_ = 0;

    // P3: per-command-buffer state cache to avoid redundant dkCmdBufBind*/Set* calls on every draw.
    bool state_cache_ = true;
    // P4: hardware lossless compression on large non-integer color targets (saves LPDDR4 bandwidth on Tegra X1).
    bool hw_compression_ = true;
    // P4b: live resolution scale (360p-1080p) and lightweight R3 debug menu / HUD overlay.
    float res_scale_ = 1.0f;
    int shadow_mode_ = 0; // P8a/G183/G184d: 0 = Full, 1 = Half-Rate, 2 = Off, 3 = Chars Only, 4 = Low (256px)
    uint32_t shadow_clear_gen_ = 1; // S3-M: bumped on shadow_mode/res_scale change so both 1024x1024 and 512x512 re-clear
    const Target* shadow_blur_target_ = nullptr; // G184d: last actually rendered MEM1 shadow blur for Half-Rate
    uint32_t shadow_blur_dim_ = 0;               // G184d: pitch/height of shadow_blur_target_
    uint64_t shadow_half_overwritten_ = 0;       // G184d: diagnostic count of cpu_wrote hits on Half-Rate blur
    bool can_skip_half_shadow(uint32_t dim) const {
        return shadow_mode_ == 1 && (frame_number_ & 1u) != 0 &&
               shadow_blur_target_ != nullptr && !shadow_blur_target_->evicted &&
               shadow_blur_target_->written != 0 && shadow_blur_dim_ == dim;
    }
    struct SoRange { uint32_t start, end; };
    std::vector<SoRange> so_ranges_curr_, so_ranges_prev_; // G183: stream-out buffers (character meshes) for Chars Only shadows
    bool is_so_buffer_addr(uint32_t addr) const {
        for (const auto& r : so_ranges_curr_) if (addr >= r.start && addr < r.end) return true;
        for (const auto& r : so_ranges_prev_) if (addr >= r.start && addr < r.end) return true;
        return false;
    }
    bool bloom_enabled_ = true; // P8c: optional skip of 864x480 bloom/blur post-process (0x28BC2800)
    bool bloom_cleared_ = false;
    // P10: L1D-resident fast lookup caches and 256-bit target address bloom filter for draw() hot paths.
    uint64_t target_bloom_[4] = {};
    void target_bloom_add(uint32_t addr) {
        const uint32_t h1 = (addr >> 8) & 255u;
        const uint32_t h2 = ((addr >> 12) ^ (addr >> 18)) & 255u;
        target_bloom_[h1 >> 6] |= 1ull << (h1 & 63u);
        target_bloom_[h2 >> 6] |= 1ull << (h2 & 63u);
    }
    bool target_bloom_may_contain(uint32_t addr) const {
        const uint32_t h1 = (addr >> 8) & 255u;
        const uint32_t h2 = ((addr >> 12) ^ (addr >> 18)) & 255u;
        return ((target_bloom_[h1 >> 6] >> (h1 & 63u)) & 1u) != 0 &&
               ((target_bloom_[h2 >> 6] >> (h2 & 63u)) & 1u) != 0;
    }
    struct SamplerFast { uint64_t key = 0; uint32_t index = 0; bool valid = false; };
    SamplerFast sampler_fast_[64] = {};
    struct TexFast { uint64_t key = 0; Texture* tex = nullptr; };
    TexFast tex_fast_[256] = {};
    struct ShaderFast { uint64_t key = 0; const Shader* sh = nullptr; bool valid = false; };
    ShaderFast shader_fast_[256] = {};
    DkMemBlock overlay_buf_ = nullptr;
    DkImage overlay_img_{};
    bool overlay_made_ = false;
    uint32_t overlay_h_ = 0;
    uint32_t overlay_gen_ = 0;
    std::chrono::steady_clock::time_point overlay_last_{};
    std::chrono::steady_clock::time_point hud_start_ = std::chrono::steady_clock::now();
    uint64_t hud_frames_ = 0, hud_draws_ = 0;
    double hud_draw_secs_ = 0.0;
    uint64_t hud_busy_ticks_ = 0, hud_idle_ticks_ = 0;
    // S2-R: per frame (ff_*) and the longest frame of each heartbeat (lf_*), with what the renderer spent on first uses.
    double ff_tex_s_ = 0, ff_shader_s_ = 0, ff_rec_prev_ = 0;
    uint32_t ff_tex_loads_ = 0, ff_shaders_ = 0;
    std::chrono::steady_clock::time_point ff_last_end_{};
    double lf_s_ = 0, lf_rec_s_ = 0, lf_tex_s_ = 0, lf_shader_s_ = 0;
    uint32_t lf_tex_loads_ = 0, lf_shaders_ = 0, lf_over20_ = 0, lf_over34_ = 0;
    uint64_t lf_frame_ = 0;
    uint32_t color_target_flags(bool write_back, bool integer, uint32_t pitch, uint32_t height) const {
        uint32_t flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
        if (hw_compression_ && !write_back && !integer && pitch >= 128 && height >= 128) {
            flags |= DkImageFlags_HwCompression;
        }
        return flags;
    }
    struct StateCache {
        bool rt_valid = false;
        bool guest_ssbo_bound = false;
        uint32_t color_count = 0;
        const Target* colors[8] = {};
        const Target* depth = nullptr;
        const DkShader* vs = nullptr;
        const DkShader* ps = nullptr;
        DkRasterizerState rs{};
        bool has_rs = false;
        DkColorState cs{};
        bool has_cs = false;
        DkColorWriteState cws{};
        bool has_cws = false;
        uint32_t blend_count = 0;
        DkBlendState blends[8]{};
        float blend_const[4] = {};
        bool has_blend_const = false;
        DkDepthStencilState ds{};
        bool has_ds = false;
        bool has_stencil = false;
        uint32_t stencil_front = 0, stencil_back = 0;
        DkViewport vp{};
        bool has_vp = false;
        DkScissor sc{};
        bool has_sc = false;
        float point_size = -1.0f;
        int restart_enabled = -1;
        uint32_t restart_val = 0xFFFFFFFFu;
        uint32_t vs_tex_valid = 0, ps_tex_valid = 0;
        DkResHandle vs_tex[latte::abi::kTextureSlots] = {};
        DkResHandle ps_tex[latte::abi::kTextureSlots] = {};
        uint32_t vs_ubo_valid = 0, ps_ubo_valid = 0;
        DkBufExtents vs_ubo[16] = {};
        DkBufExtents ps_ubo[16] = {};
    } state_{};
    void invalidate_state() { state_ = {}; }

    // P8b: static guest index buffer cache (avoids per-frame CPU endian-swap into uncached arena).
    struct IdxKey {
        uint32_t address, count, type, marker;
        bool operator==(const IdxKey&) const = default;
    };
    struct IdxKeyHash {
        size_t operator()(const IdxKey& k) const {
            uint64_t h = (uint64_t{k.address} << 32) | k.count;
            h ^= ((uint64_t{k.type} << 32) | k.marker) * 0xBF58476D1CE4E5B9ull;
            h *= 0x94D049BB133111EBull;
            return static_cast<size_t>(h ^ (h >> 32));
        }
    };
    struct CachedIdx {
        DkGpuAddr gpu = 0;
        uint32_t address = 0;
        uint32_t guest_bytes = 0;
        uint64_t hash = 0;
        uint8_t rebuilds = 0;
        bool u16 = false;
        bool dirty = false;
        bool dynamic = false;
    };
    DkMemBlock idx_cache_mem_ = nullptr;
    uint32_t idx_cache_used_ = 0;
    bool idx_cache_reset_needed_ = false;
    bool idx_cache_uploaded_ = false;
    std::unordered_map<IdxKey, CachedIdx, IdxKeyHash> idx_cache_;
    std::unordered_map<uint32_t, std::vector<CachedIdx*>> idx_pages_;
    uint64_t idx_hits_ = 0, idx_misses_ = 0, idx_dynamic_ = 0;
    void mark_indices_dirty(uint32_t address, uint64_t end);
};

DkRenderer::DkRenderer() {
    DkDeviceMaker dm;
    dkDeviceMakerDefaults(&dm);
    dm.cbDebug = dk_debug;
    dm.userData = this;
    dm.flags = DkDeviceFlags_DepthZeroToOne | DkDeviceFlags_OriginUpperLeft;
    device_ = dkDeviceCreate(&dm);
    DkQueueMaker qm;
    dkQueueMakerDefaults(&qm, device_);
    qm.flags = DkQueueFlags_Graphics | DkQueueFlags_Compute;
    queue_ = dkQueueCreate(&qm);
    for (Slot& s : slots_) {
        s.memory = make_block(kCmdMemory, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, nullptr);
        s.arena = make_block(kArenaSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, nullptr);
        DkCmdBufMaker cm;
        dkCmdBufMakerDefaults(&cm, device_);
        s.cmd = dkCmdBufCreate(&cm);
    }
    code_ = make_block(kCodeMemory, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code, nullptr);
    idx_cache_mem_ = make_block(kIdxCacheBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached, nullptr);
    flip_face_ = env_on("TTT2_NX_FLIP_FACE");
    flip_viewport_ = env_on("TTT2_NX_FLIP_VIEWPORT");
    gpu_check_ = env_on("TTT2_NX_GPU_CHECK");
    invalidate_ = env_on("TTT2_NX_INVALIDATE");
    if (const char* v = std::getenv("TTT2_NX_STATE_CACHE"); v && std::strcmp(v, "0") == 0) state_cache_ = false;
    if (const char* v = std::getenv("TTT2_NX_SHADERCHECK"); v && std::strcmp(v, "1") == 0) shader_check_ = true; // S2-S
    if (const char* v = std::getenv("TTT2_NX_TEXFAST")) texfast_mode_ = std::strcmp(v, "ab") == 0 ? 2u : std::strcmp(v, "0") == 0 ? 0u : 1u; // S2-U
    texfast_check_ = env_on("TTT2_NX_TEXFAST_CHECK");
    if (const char* v = std::getenv("TTT2_NX_TEXDIRECT")) texdirect_mode_ = std::strcmp(v, "ab") == 0 ? 2u : std::strcmp(v, "0") == 0 ? 0u : 1u; // S2-W
    if (const char* v = std::getenv("TTT2_NX_HW_COMP"); v && std::strcmp(v, "0") == 0) hw_compression_ = false;
    if (const char* v = std::getenv("TTT2_NX_GPU_TIMING")) timing_level_ = static_cast<uint32_t>(std::atoi(v));
    timing_ = timing_level_ != 0;
    timing_marks_ = timing_level_ >= 2 ? kTimingMarksPerDraw : kTimingMarks;
    timing_block_ = make_block((kSlots * timing_marks_ * kTimingStride + DK_MEMBLOCK_ALIGNMENT - 1) & ~(DK_MEMBLOCK_ALIGNMENT - 1),
                               DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, nullptr);
    if (timing_block_ == nullptr) timing_ = false;
    if (timing_) {
        std::fprintf(stderr, "ttt2: deko3d: GPU timing %s (level %u)\n", timing_ ? "on" : "FAILED", timing_level_);
    }
    prealloc_image_blocks(); // build 7 (G136)
    if (const char* v = std::getenv("TTT2_NX_FEEDBACK_COPY"); v && std::strcmp(v, "draw") == 0) feedback_once_ = false;
    if (const char* v = std::getenv("TTT2_NX_FEEDBACK_COPY"); v && std::strcmp(v, "once") == 0) feedback_same_ps_ = false;
    std::fprintf(stderr, "ttt2: deko3d: TTT2_NX_FEEDBACK_COPY %s\n", !feedback_once_ ? "draw (every draw)"
                 : feedback_same_ps_ ? "ps (once per frame and PS, G148 a)" : "once (per frame)");
    if (const char* v = std::getenv("TTT2_NX_SEG_WATCH"); v && *v) { // build 5 (G134)
        seg_watch_ = static_cast<uint32_t>(std::strtoul(v, nullptr, 16));
        if (const char* colon = std::strchr(v, ':')) seg_watch_ms_ = std::atof(colon + 1);
        std::fprintf(stderr, "ttt2: deko3d: segment watch: target 0x%08X over %.1f ms%s\n", seg_watch_, seg_watch_ms_,
                     timing_ ? "" : " (NOT active: needs TTT2_NX_GPU_TIMING=1)");
        if (!timing_) seg_watch_ = 0;
    }
    if (const char* v = std::getenv("TTT2_NX_BLOCKS"); v && std::strcmp(v, "0") == 0) blocks_from_targets_on_ = false;
    if (const char* v = std::getenv("TTT2_NX_BLOCKS_LEVEL0"); v && std::strcmp(v, "0") == 0) blocks_one_level_ = false;
    if (const char* v = std::getenv("TTT2_NX_KEEP_GPU_TEX"); v && std::strcmp(v, "0") == 0) keep_gpu_tex_ = false;
    if (const char* v = std::getenv("TTT2_NX_TILED_CACHE"); v && std::strcmp(v, "1") == 0) tiled_cache_ = true;
    if (const char* v = std::getenv("TTT2_NX_TILE_SIZE"); v && *v) {
        unsigned w = 0, h = 0;
        const int n = std::sscanf(v, "%ux%u", &w, &h);
        if (n == 1) h = w;
        const auto pow2 = [](unsigned x) { return x >= 16 && x <= 16384 && !(x & (x - 1)); };
        if (n >= 1 && pow2(w) && pow2(h)) {
            tile_w_ = w;
            tile_h_ = h;
        }
    }
    if (const char* v = std::getenv("TTT2_NX_DEPTH_COMPRESSION"); v) depth_compression_ = std::strcmp(v, "0") != 0;
    if (const char* v = std::getenv("TTT2_NX_DEPTH_PART"); v && std::strcmp(v, "0") == 0) depth_part_on_ = false;
    std::fprintf(stderr, "ttt2: deko3d: depth read as a smaller texture: %s (G147 b, TTT2_NX_DEPTH_PART)\n",
                 depth_part_on_ ? "its part copied; new depth buffers cleared to 1.0" : "whole buffer in place (as before)");
    if (const char* v = std::getenv("TTT2_NX_TARGET_1D"); v && std::strcmp(v, "0") == 0) target_1d_ = false;
    if (const char* v = std::getenv("TTT2_NX_DEPTH_NOOP"); v && std::strcmp(v, "0") != 0) depth_noop_ = true;
    if (const char* v = std::getenv("TTT2_NX_BARRIER_COUNT"); v && std::strcmp(v, "0") == 0) barrier_count_ = false;
    std::fprintf(stderr, "ttt2: deko3d: depth test ALWAYS without writes: %s (G157, TTT2_NX_DEPTH_NOOP)\n",
                 depth_noop_ ? "turned off" : "kept");
    std::fprintf(stderr, "ttt2: deko3d: tiled cache %s (tiles %ux%u, TTT2_NX_TILED_CACHE), depth compression %s (TTT2_NX_DEPTH_COMPRESSION) (G142)\n",
                 tiled_cache_ ? "ON" : "off", tile_w_, tile_h_, depth_compression_ ? "ON" : "off");
    std::fprintf(stderr, "ttt2: deko3d: GPU-made textures kept while their memory is unchanged (b10): %s\n", keep_gpu_tex_ ? "on" : "off");
    if (const char* v = std::getenv("TTT2_NX_KICK_DRAWS")) kick_draws_ = static_cast<uint32_t>(std::atoi(v));
    if (const char* v = std::getenv("TTT2_NX_KC_UBO"); v && std::strcmp(v, "0") == 0) kc_ubo_ = false;
    if (const char* v = std::getenv("TTT2_NX_TARGET_PAGES"); v && std::strcmp(v, "0") == 0) target_pages_on_ = false; // S3-ZB
    if (const char* v = std::getenv("TTT2_NX_SKIP_EMPTY_FLUSH"); v && std::strcmp(v, "0") == 0) skip_empty_flush_ = false; // S3-AC
    zeros_ = make_block(DK_MEMBLOCK_ALIGNMENT, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, nullptr);
    if (zeros_ != nullptr) std::memset(dkMemBlockGetCpuAddr(zeros_), 0, DK_MEMBLOCK_ALIGNMENT);
    if (zeros_ == nullptr) kc_ubo_ = false;
    std::fprintf(stderr, "ttt2: deko3d: uniform blocks read as %s\n",
                 kc_ubo_ ? "uniform buffers where shaders.dkc has them (F2.5b)" : "storage buffers (TTT2_NX_KC_UBO=0)");
    if (kick_draws_) std::fprintf(stderr, "ttt2: deko3d: submitting every %u draws\n", kick_draws_);
    block_probe_on_ = env_on("TTT2_NX_BLOCK_PROBE"); // F2.5j: off unless asked (prueba S done)
    std::fprintf(stderr, "ttt2: deko3d: block compression probe (F2.5i) %s\n",
                 block_probe_on_ ? "on: the first 48 draws into R16G16B16A16/R32G32B32A32 targets, to logs/blocks"
                                 : "off (TTT2_NX_BLOCK_PROBE=1 turns it on)");
    tex_reports_ = env_on("TTT2_NX_TEX_REPORTS"); // S2-X
    mip_check_on_ = tex_reports_;
    if (const char* v = std::getenv("TTT2_NX_MIP_CHECK")) mip_check_on_ = std::strcmp(v, "0") != 0;
    std::fprintf(stderr, "ttt2: deko3d: level copy check (F2.5k) %s\n",
                 mip_check_on_ ? "on: the first 120 level copies into compressed textures, compared with their targets"
                               : "off (TTT2_NX_MIP_CHECK=1 turns it on)");
    std::fprintf(stderr, "ttt2: deko3d: S2-X: texture, block and level reports %s; block copies from targets: %s\n",
                 tex_reports_ ? "on (TTT2_NX_TEX_REPORTS)" : "off (TTT2_NX_TEX_REPORTS=1 turns them on)",
                 blocks_one_level_ ? "level 0 only" : "all levels");
    if (const char* v = std::getenv("TTT2_NX_WRITE_BACK"); v && std::strcmp(v, "0") == 0) write_back_on_ = false;
    if (const char* v = std::getenv("TTT2_NX_PAINT_WRITE_BACK"); v && std::strcmp(v, "0") == 0) paint_write_back_ = false;
    dump_on_ = env_on("TTT2_NX_DUMP"); // G132
    if (dump_on_) std::fprintf(stderr, "ttt2: deko3d: target dumps on (ZL + R3 + left; TTT2_NX_DUMP)\n");
    skip_stream_out_ = env_on("TTT2_NX_SKIP_SO");
    if (skip_stream_out_) std::fprintf(stderr, "ttt2: deko3d: stream-out draws skipped (TTT2_NX_SKIP_SO)\n");
    skip_inert_ = env_on("TTT2_NX_SKIP_INERT"); // G159 (C5)
    if (const char* v = std::getenv("TTT2_NX_LAZY_BARRIER"); v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0))
        lazy_barrier_ = true;
    if (const char* v = std::getenv("TTT2_NX_SMART_TEX_BARRIER"); v && std::strcmp(v, "0") == 0)
        smart_tex_barrier_ = false;
    std::fprintf(stderr, "ttt2: deko3d: smart texture overwrite barrier (TTT2_NX_SMART_TEX_BARRIER): %s\n",
                 smart_tex_barrier_ ? "on" : "off");
    // G159 (C1): on by default since G160 (b22-2: 0 of ~470 checked copies different, ~4.5x less time); =0 turns it off.
    bool fast_copysurf = true;
    if (const char* v = std::getenv("TTT2_NX_FAST_COPYSURF"); v && std::strcmp(v, "0") == 0) fast_copysurf = false;
    gpu::set_fast_surface_copy(fast_copysurf);
    std::fprintf(stderr, "ttt2: deko3d: draws that write nothing: %s (G159 C5, TTT2_NX_SKIP_INERT); GX2CopySurface on the CPU: %s "
                         "(G159 C1, TTT2_NX_FAST_COPYSURF); both live in the debug menu\n",
                 skip_inert_ ? "skipped" : "counted", fast_copysurf ? "by micro tile rows" : "element by element");
    if (const char* v = std::getenv("TTT2_NX_ALPHA8"); v && std::strcmp(v, "0") == 0) alpha_test8_ = false;
    std::fprintf(stderr, "ttt2: deko3d: alpha test at 8 bits (G153 f, TTT2_NX_ALPHA8; shaders of dkc51 on): %s\n",
                 alpha_test8_ ? "on" : "off");
    if (write_back_on_) {
        write_back_mem_ = make_block(kWriteBackStaging * kWriteBackBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
                                     nullptr);
        if (write_back_mem_ == nullptr) write_back_on_ = false;
        for (uint32_t i = kWriteBackStaging; i-- > 0;) write_back_free_.push_back(i);
    }
    std::fprintf(stderr, "ttt2: deko3d: write-back of colour targets up to %u KiB (F2.5j) %s\n", kWriteBackBytes >> 10,
                 write_back_on_ ? "on" : "off (TTT2_NX_WRITE_BACK=0 or no memory)");
    tex_level0_all_ = env_on("TTT2_NX_TEX_LEVEL0");
    if (tex_level0_all_) std::fprintf(stderr, "ttt2: deko3d: every texture sampled at its base level only (TTT2_NX_TEX_LEVEL0)\n");
    { // G153: the switches the debug menu changes live start with settings.ini's values (read back every frame)
        auto& ds = host::nx::debug_state();
        ds.feedback_copy.store(!feedback_once_ ? 2 : feedback_same_ps_ ? 1 : 0, std::memory_order_relaxed);
        ds.blocks_from_targets.store(blocks_from_targets_on_, std::memory_order_relaxed);
        ds.keep_gpu_tex.store(keep_gpu_tex_, std::memory_order_relaxed);
        ds.depth_part.store(depth_part_on_, std::memory_order_relaxed);
        ds.target_1d.store(target_1d_, std::memory_order_relaxed);
        ds.skip_stream_out.store(skip_stream_out_, std::memory_order_relaxed);
        ds.alpha_test8.store(alpha_test8_, std::memory_order_relaxed);
        ds.skip_inert.store(skip_inert_, std::memory_order_relaxed);           // G159 (C5)
        ds.lazy_barrier.store(lazy_barrier_, std::memory_order_relaxed);       // G183 (G1)
        ds.fast_surface_copy.store(fast_copysurf, std::memory_order_relaxed);  // G159 (C1)
    }
    if (gpu_check_) {
        readback_ =make_block((kReadbackSize + DK_MEMBLOCK_ALIGNMENT - 1) & ~(DK_MEMBLOCK_ALIGNMENT - 1),
                               DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached, nullptr);
        mkdir(kFramesDir, 0777);
        std::fprintf(stderr, "ttt2: deko3d: GPU checks on (readback %s; images to %s)\n", readback_ ? "ok" : "FAILED",
                     kFramesDir);
        if (readback_ == nullptr) gpu_check_ = false;
    }
    const bool tri_vs_ok = load_embedded(st_tri_vs_, nx_st_tri_vs_dksh, nx_st_tri_vs_dksh_size);
    const bool fxaa_fs_ok = load_embedded(fxaa_fs_, nx_fxaa_fs_dksh, nx_fxaa_fs_dksh_size);
    const bool gsr1_fs_ok = load_embedded(gsr1_fs_, nx_gsr1_fs_dksh, nx_gsr1_fs_dksh_size);
    if (gpu_check_) { // (first in the code memory: no other shader ran or was prefetched before them)
        selftest_ok_ = tri_vs_ok &&
                       load_embedded(st_solid_fs_, nx_st_solid_fs_dksh, nx_st_solid_fs_dksh_size) &&
                       load_embedded(st_guest_vs_, nx_st_guest_vs_dksh, nx_st_guest_vs_dksh_size) &&
                       load_embedded(st_guest_fs_, nx_st_guest_fs_dksh, nx_st_guest_fs_dksh_size) &&
                       load_embedded(st_probe_vs_, nx_st_probe_vs_dksh, nx_st_probe_vs_dksh_size) &&
                       load_embedded(st_tex_fs_, nx_st_tex_fs_dksh, nx_st_tex_fs_dksh_size) &&
                       create_image(st_image_, DkImageFormat_RGBA8_Unorm, kScreenWidth, kScreenHeight,
                                    DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine);
        std::fprintf(stderr, "ttt2: deko3d: draw self-test %s (%u bytes of shader code)\n", selftest_ok_ ? "ready" : "FAILED",
                     code_used_);
    }
    std::fprintf(stderr, "ttt2: deko3d: descriptor and shader cache invalidation %s\n",
                 invalidate_ ? "ON (each command buffer and after shader code is loaded)" : "off");

    // Plan A: the GPU reads guest memory where it is. MEM2 is committed whole first (the loader commits
    // sections and the heaps the rest; committing again only fills gaps).
    const auto t0 = std::chrono::steady_clock::now();
    commit_guest_memory(layout::kMem2Base, layout::kMem2End - layout::kMem2Base);
    mem2_ = make_block(layout::kMem2End - layout::kMem2Base, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
                       guest_base() + layout::kMem2Base);
    mem1_ = make_block(layout::kMem1Size, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
                       guest_base() + layout::kMem1Base);
    if (mem2_ && mem1_) host::nx::set_gpu_reads_guest(true);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "ttt2: deko3d: guest memory for the GPU: MEM2 %s (GPU 0x%llX), MEM1 %s (GPU 0x%llX), %.1f ms\n",
                 mem2_ ? "mapped" : "FAILED", mem2_ ? static_cast<unsigned long long>(dkMemBlockGetGpuAddr(mem2_)) : 0ull,
                 mem1_ ? "mapped" : "FAILED", mem1_ ? static_cast<unsigned long long>(dkMemBlockGetGpuAddr(mem1_)) : 0ull,
                 ms);

    // The grey texture and its samplers, in descriptor sets bound with every command buffer.
    create_image(null_image_, DkImageFormat_RGBA8_Unorm, 1, 1, DkImageFlags_UsageRender);
    descriptors_ = make_block(kDescriptorBlock, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, nullptr);
    {
        auto* base = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(descriptors_));
        DkImageView view;
        dkImageViewDefaults(&view, &null_image_);
        DkImageDescriptor image;
        dkImageDescriptorInitialize(&image, &view, false, false);
        std::memcpy(base, &image, sizeof image);
        DkSampler plain, compare;
        dkSamplerDefaults(&plain);
        plain.minFilter = plain.magFilter = DkFilter_Linear;
        plain.wrapMode[0] = plain.wrapMode[1] = plain.wrapMode[2] = DkWrapMode_Clamp;
        compare = plain;
        compare.compareEnable = true;
        compare.compareOp = DkCompareOp_Lequal;
        DkSamplerDescriptor sd[2];
        dkSamplerDescriptorInitialize(&sd[0], &plain);
        dkSamplerDescriptorInitialize(&sd[1], &compare);
        std::memcpy(base + kSamplerDescriptorsAt, sd, sizeof sd);
        if (tri_vs_ok && fxaa_fs_ok && sampler_descriptors_ < kSamplerDescriptors) {
            DkSampler fx_smp;
            dkSamplerDefaults(&fx_smp);
            fx_smp.wrapMode[0] = fx_smp.wrapMode[1] = fx_smp.wrapMode[2] = DkWrapMode_ClampToEdge;
            fx_smp.magFilter = fx_smp.minFilter = DkFilter_Linear;
            fx_smp.mipFilter = DkMipFilter_None;
            DkSamplerDescriptor fx_sd;
            dkSamplerDescriptorInitialize(&fx_sd, &fx_smp);
            fxaa_sampler_ = sampler_descriptors_++;
            std::memcpy(base + kSamplerDescriptorsAt + fxaa_sampler_ * kDescriptorBytes, &fx_sd, sizeof fx_sd);
            fxaa_ready_ = true;
            gsr1_ready_ = gsr1_fs_ok;
        }
        DkCmdBuf c = cmd(); // (binds the descriptor sets)
        DkImageView target;
        dkImageViewDefaults(&target, &null_image_);
        const DkImageView* t = &target;
        dkCmdBufBindRenderTargets(c, &t, 1, nullptr);
        DkScissor one = {0, 0, 1, 1};
        dkCmdBufSetScissors(c, 0, &one, 1);
        // Mid grey, opaque (F2.3b): a texture of zeros left every textured draw black or fully transparent on the
        // console (nothing showed); grey shows the geometry until textures are real (F2.4).
        dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, 0.5f, 0.5f, 0.5f, 1.0f);
        nx_barrier(c, DkBarrier_Full, DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image);
    }
    load_dkc();
    load_persist(); // S2-T
    init_records(); // B1

    if (const char* v = std::getenv("TTT2_NX_PRESENT"); v && std::strcmp(v, "0") == 0) present_ = false;
    if (present_) {
        DkImageLayoutMaker lm;
        dkImageLayoutMakerDefaults(&lm, device_);
        lm.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_Usage2DEngine;
        lm.format = DkImageFormat_RGBA8_Unorm;
        lm.dimensions[0] = kScreenWidth;
        lm.dimensions[1] = kScreenHeight;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &lm);
        const uint32_t align = dkImageLayoutGetAlignment(&layout);
        const uint32_t size = (static_cast<uint32_t>(dkImageLayoutGetSize(&layout)) + align - 1) & ~(align - 1);
        fb_memory_ = make_block((3 * size + DK_MEMBLOCK_ALIGNMENT - 1) & ~(DK_MEMBLOCK_ALIGNMENT - 1),
                                DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, nullptr);
        const DkImage* images[3];
        for (uint32_t i = 0; i < 3; ++i) {
            dkImageInitialize(&fb_[i], &layout, fb_memory_, i * size);
            images[i] = &fb_[i];
        }
        DkSwapchainMaker sm;
        dkSwapchainMakerDefaults(&sm, device_, nwindowGetDefault(), images, 3);
        swapchain_ = dkSwapchainCreate(&sm);
        scan_made_ = create_image(scan_, DkImageFormat_RGBA8_Unorm, kScreenWidth, kScreenHeight,
                                  DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine);
        // P4b: lightweight RGBA8 overlay (480x208, ~390 KiB) for R3 debug menu & HUD.
        constexpr uint32_t kOvBytes = (host::nx::kDebugOverlayW * host::nx::kDebugOverlayH * 4 + DK_MEMBLOCK_ALIGNMENT - 1) &
                                      ~(DK_MEMBLOCK_ALIGNMENT - 1);
        overlay_buf_ = make_block(kOvBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, nullptr);
        if (overlay_buf_ != nullptr) {
            overlay_made_ = create_image(overlay_img_, DkImageFormat_RGBA8_Unorm, host::nx::kDebugOverlayW,
                                         host::nx::kDebugOverlayH, DkImageFlags_Usage2DEngine);
        }
    }
    std::fprintf(stderr, "ttt2: deko3d: presentation %s; front face %s, viewport %s\n",
                 present_ ? (swapchain_ ? "on (3 images 1280x720)" : "FAILED") : "off", flip_face_ ? "flipped" : "as Vulkan",
                 flip_viewport_ ? "flipped" : "as Vulkan");
    flush();
}

// ----------------------------------------------------------------- command buffers and memory

// The command buffer of the next slot, once the GPU finished its last use.
void DkRenderer::begin_slot() {
    Slot& s = slots_[slot_];
    if (s.value > completed_.load()) {
        const auto t0 = std::chrono::steady_clock::now();
        const host::nx::RcScope rc_scope_(host::nx::kRcSlotWait); // S2-V
        wait_for(s.value);
        slot_wait_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    for (DkMemBlock b : s.garbage) dkMemBlockDestroy(b);
    s.garbage.clear();
    if (timing_) timing_harvest(slot_); // (finished: waited for above, or completed_ already past it)
    if (!block_probes_.empty()) block_probe_harvest();
    if (!mip_checks_.empty()) mip_check_harvest();
    dkCmdBufClear(s.cmd);
    dkCmdBufAddMemory(s.cmd, s.memory, 0, kCmdMemory);
    s.arena_used = 0;
    recording_ = true;
    invalidate_state();
    const DkGpuAddr d = dkMemBlockGetGpuAddr(descriptors_);
    dkCmdBufBindImageDescriptorSet(s.cmd, d, kImageDescriptors);
    dkCmdBufBindSamplerDescriptorSet(s.cmd, d + kSamplerDescriptorsAt, kSamplerDescriptors);
    if (tiled_cache_) { // G142 b
        if (tile_w_ != 128 || tile_h_ != 128) dkCmdBufSetTileSize(s.cmd, tile_w_, tile_h_);
        dkCmdBufTiledCacheOp(s.cmd, DkTiledCacheOp_Enable);
    }
    if (mem2_ != nullptr && mem1_ != nullptr) {
        const DkGpuAddr m2 = dkMemBlockGetGpuAddr(mem2_), m1 = dkMemBlockGetGpuAddr(mem1_);
        const uint32_t m2_size = layout::kMem2End - layout::kMem2Base, m1_size = layout::kMem1Size;
        const DkBufExtents guest[6] = {{m2, m2_size}, {m2, m2_size}, {m1, m1_size}, {m1, m1_size}, {m2, m2_size}, {m1, m1_size}};
        dkCmdBufBindStorageBuffers(s.cmd, DkStage_Vertex, 0, guest, 6);
        dkCmdBufBindStorageBuffers(s.cmd, DkStage_Fragment, 0, guest, 6);
        dkCmdBufBindVtxAttribState(s.cmd, nullptr, 0);
        dkCmdBufBindVtxBufferState(s.cmd, nullptr, 0);
        state_.guest_ssbo_bound = true;
    }
    if (invalidate_) { // F2.3e
        nx_barrier(s.cmd, DkBarrier_None, DkInvalidateFlags_Descriptors | DkInvalidateFlags_Shader);
        code_loaded_ = false;
        NX_STAT(++invalidations_);
    }
    if (timing_) {
        timing_label_ = ~0ull;
        timing_mark(s.cmd, kLabelStart);
    }
}

// F2.3i. A full slot leaves the open segment running (only the end mark still goes in).
void DkRenderer::timing_mark(DkCmdBuf c, uint64_t label, uint32_t color_format, uint32_t depth_format,
                             const Shader* vs, const Shader* ps) {
    Slot& s = slots_[slot_];
    if (label != kLabelEnd && s.marks.size() >= timing_marks_ - 1) return;
    const DkGpuAddr at = dkMemBlockGetGpuAddr(timing_block_) + (slot_ * timing_marks_ + s.marks.size()) * kTimingStride;
    dkCmdBufReportCounter(c, DkCounter_Timestamp, at);
    if (timing_level_ >= 2) {
        dkCmdBufReportCounter(c, DkCounter_FragmentShaderInvocations, at + 16);
        dkCmdBufReportCounter(c, DkCounter_VertexShaderInvocations, at + 32);
    }
    s.marks.push_back({label, 0, color_format, depth_format, vs, ps});
    timing_label_ = label;
}

// F2.3j: what was recorded so far goes to the GPU; the slot (its fence, arena and bound state) goes on.
void DkRenderer::kick() {
    std::lock_guard lock(fence_mutex_);
    dkQueueSubmitCommands(queue_, dkCmdBufFinishList(slots_[slot_].cmd));
    dkQueueFlush(queue_);
    since_kick_ = 0;
    ++kicks_;
}

// F2.3i: the timestamps of a finished slot (slots are reused in submission order, so read in that order).
void DkRenderer::timing_harvest(uint32_t index) {
    Slot& s = slots_[index];
    if (s.marks.size() >= 2) {
        const auto* base = static_cast<const uint8_t*>(dkMemBlockGetCpuAddr(timing_block_)) + index * timing_marks_ * kTimingStride;
        const auto ts = [&](size_t i) {
            uint64_t v;
            std::memcpy(&v, base + i * kTimingStride + 8, 8); // {payload, timestamp}
            return v;
        };
        const auto counter = [&](size_t i, uint32_t at) {
            uint64_t v;
            std::memcpy(&v, base + i * kTimingStride + at, 8); // {value, timestamp}
            return v;
        };
        const uint64_t first = ts(0), last = ts(s.marks.size() - 1);
        if (timing_last_end_ != 0 && first > timing_last_end_) timing_idle_ += first - timing_last_end_;
        if (last > first) timing_busy_ += last - first;
        if (timing_first_ == 0) timing_first_ = first;
        timing_last_ = timing_last_end_ = last;
        ++timing_submissions_;
        const bool trace = host::nx::g_ft_on.load(std::memory_order_relaxed); // G132
        if (trace) host::nx::ft(host::nx::kFtGpuSlot, static_cast<uint32_t>(s.value));
        uint64_t watch_ticks = 0; // build 5: TTT2_NX_SEG_WATCH
        uint32_t watch_segments = 0;
        for (size_t i = 0; i + 1 < s.marks.size(); ++i) {
            const TimingMark& m = s.marks[i];
            TimingSum& t = timing_sums_[m.label];
            const uint64_t a = ts(i), b = ts(i + 1);
            if (trace && (m.draws != 0 || (b > a && b - a >= 640))) { // G132: segments with draws or over ~1 us
                const uint64_t units = b > a ? std::min<uint64_t>((b - a) >> 6, 0xFFFFFF) : 0;
                host::nx::ft(host::nx::kFtGpuSegTarget, static_cast<uint32_t>(m.label >> 32));
                host::nx::ft(host::nx::kFtGpuSegSize, static_cast<uint32_t>(m.label));
                host::nx::ft(host::nx::kFtGpuSegTime, static_cast<uint32_t>(units << 8 | std::min<uint32_t>(m.draws, 255)));
            }
            if (seg_watch_ != 0 && static_cast<uint32_t>(m.label >> 32) == seg_watch_) { // build 5
                if (b > a) watch_ticks += b - a;
                ++watch_segments;
            }
            if (b > a) t.ticks += b - a;
            t.draws += m.draws;
            ++t.segments;
            t.color_format = m.color_format;
            t.depth_format = m.depth_format;
            if (timing_level_ >= 2 && m.vs != nullptr && m.ps != nullptr) {
                PairSum& q = timing_pairs_[m.vs->key * 0x9E3779B97F4A7C15ull ^ m.ps->key];
                if (b > a) q.ticks += b - a;
                q.draws += m.draws;
                const uint64_t f0 = counter(i, 16), f1 = counter(i + 1, 16), v0 = counter(i, 32), v1 = counter(i + 1, 32);
                if (f1 > f0) q.fragments += f1 - f0;
                if (v1 > v0) q.vertices += v1 - v0;
                q.label = m.label;
                q.vs = m.vs;
                q.ps = m.ps;
            }
        }
        if (seg_watch_ != 0 && watch_segments != 0) { // build 5 (G134)
            const double ms = static_cast<double>(watch_ticks) / 614400.0; // (GPU timer at 614.4 MHz)
            if (ms > seg_watch_ms_ && seg_watch_heavy_ < 16) {
                ++seg_watch_heavy_;
                seg_watch_want_light_ = true;
                seg_watch_report(s, ms, watch_segments, true);
            } else if (ms < 1.0 && seg_watch_want_light_ && !s.watch.empty() && seg_watch_light_ < 16) {
                ++seg_watch_light_;
                seg_watch_want_light_ = false;
                seg_watch_report(s, ms, watch_segments, false);
            }
        }
    }
    s.marks.clear();
    s.watch.clear();
    s.watch_more = 0;
}

// Build 5 (G134): the draws of a submission into TTT2_NX_SEG_WATCH's target, by shader pair.
void DkRenderer::seg_watch_report(const Slot& s, double ms, uint32_t segments, bool heavy) {
    struct Pair {
        uint64_t vs, ps;
        uint32_t draws = 0;
        uint64_t vertices = 0;
        size_t first = 0; // index in s.watch
    };
    std::vector<Pair> pairs;
    for (size_t i = 0; i < s.watch.size(); ++i) {
        const WatchDraw& w = s.watch[i];
        auto it = std::find_if(pairs.begin(), pairs.end(), [&](const Pair& p) { return p.vs == w.vs && p.ps == w.ps; });
        if (it == pairs.end()) {
            pairs.push_back({w.vs, w.ps, 0, 0, i});
            it = pairs.end() - 1;
        }
        ++it->draws;
        it->vertices += uint64_t{w.count} * w.instances;
    }
    std::fprintf(stderr, "ttt2: deko3d: segment watch %s #%u: target 0x%08X %.2f ms GPU in %u segments, %zu draws (+%u not "
                         "kept), %zu shader pairs; frame %llu\n",
                 heavy ? "HEAVY" : "light", heavy ? seg_watch_heavy_ : seg_watch_light_, seg_watch_, ms, segments,
                 s.watch.size(), s.watch_more, pairs.size(), static_cast<unsigned long long>(frame_number_));
    for (size_t k = 0; k < pairs.size() && k < 24; ++k) {
        const Pair& p = pairs[k];
        const WatchDraw& w = s.watch[p.first];
        char tex[320];
        int at = 0;
        for (uint32_t i = 0; i < w.ntex && at < static_cast<int>(sizeof tex) - 64; ++i) {
            at += std::snprintf(tex + at, sizeof tex - at, " t%u=0x%08X %ux%u f%u p%u", i, w.tex[i], w.tex_size[i] >> 16,
                                w.tex_size[i] & 0xFFFF, w.tex_format[i], w.tex_path[i]);
            if (w.tex_source[i] != 0) at += std::snprintf(tex + at, sizeof tex - at, "<0x%08X", w.tex_source[i]);
        }
        tex[at] = 0;
        std::fprintf(stderr, "ttt2: deko3d:   pair %zu: vs %016llX ps %016llX: %u draws, %llu vertices (first: prim 0x%X, "
                             "db_depth_control 0x%X, blend 0x%X;%s)\n",
                     k, static_cast<unsigned long long>(p.vs), static_cast<unsigned long long>(p.ps), p.draws,
                     static_cast<unsigned long long>(p.vertices), w.prim, w.depth_control, w.blend,
                     w.ntex ? tex : " no textures");
    }
    std::fflush(stderr);
}

void DkRenderer::timing_report(double f, double seconds) {
    const uint64_t span = timing_last_ > timing_first_ ? timing_last_ - timing_first_ : 0;
    const double rate = span ? static_cast<double>(span) / seconds : 0.0; // ticks per second, from this window
    const double ms = rate > 0 ? 1e3 / rate / f : 0.0;                  // ticks -> ms per frame
    std::fprintf(stderr, "ttt2: deko3d: gpu timing: busy %.2f ms, idle %.2f ms per frame; %.1f submissions per frame read; "
                         "timer %.1f MHz (window span over CPU time; ~614.4 expected if NVN's ticks)\n",
                 timing_busy_ * ms, timing_idle_ * ms, timing_submissions_ / f, rate / 1e6);
    std::vector<std::pair<uint64_t, TimingSum>> sums(timing_sums_.begin(), timing_sums_.end());
    std::sort(sums.begin(), sums.end(), [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
    for (size_t i = 0; i < sums.size() && i < 14; ++i) {
        const uint64_t label = sums[i].first;
        const TimingSum& t = sums[i].second;
        char what[160];
        if (label == kLabelStart) std::snprintf(what, sizeof what, "start of submissions (clears, copies before a draw)");
        else if (label == kLabelPresent) std::snprintf(what, sizeof what, "presentation (scan to swapchain, mark)");
        else if (label == kLabelScan) std::snprintf(what, sizeof what, "scan blit");
        else {
            std::snprintf(what, sizeof what, "target 0x%08X %ux%u, %u colour (format %u), depth %s (format %u)",
                          static_cast<uint32_t>(label >> 32), static_cast<uint32_t>(label >> 18) & 0x3FFF,
                          static_cast<uint32_t>(label >> 4) & 0x3FFF, static_cast<uint32_t>(label >> 1) & 7,
                          t.color_format, (label & 1) ? "yes" : "no", t.depth_format);
        }
        std::fprintf(stderr, "ttt2: deko3d: gpu %6.2f ms %5.1f draws %4.1f segments per frame: %s\n", t.ticks * ms,
                     t.draws / f, t.segments / f, what);
    }
    std::vector<std::pair<uint64_t, PairSum>> pairs(timing_pairs_.begin(), timing_pairs_.end());
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
    for (size_t i = 0; i < pairs.size() && i < 16; ++i) {
        const PairSum& q = pairs[i].second;
        std::fprintf(stderr, "ttt2: deko3d: gpu %6.2f ms %5.1f draws %7.0f kpixels %6.1f kvertices per frame: vs %016llX "
                             "(%u GPR, %u B) ps %016llX (%u GPR, %u B) in %ux%u%s\n",
                     q.ticks * ms, q.draws / f, q.fragments / f / 1e3, q.vertices / f / 1e3,
                     static_cast<unsigned long long>(q.vs->key), q.vs->gprs, q.vs->code_size,
                     static_cast<unsigned long long>(q.ps->key), q.ps->gprs, q.ps->code_size,
                     static_cast<uint32_t>(q.label >> 18) & 0x3FFF, static_cast<uint32_t>(q.label >> 4) & 0x3FFF,
                     (q.label & 1) ? " +depth" : "");
    }
    timing_pairs_.clear();
    timing_sums_.clear();
    timing_first_ = timing_last_ = timing_busy_ = timing_idle_ = timing_submissions_ = 0;
}

uint8_t* DkRenderer::arena(uint32_t size, uint32_t align, DkGpuAddr& gpu) {
    if (size > kArenaSize) return nullptr;
    cmd();
    uint32_t offset = (slots_[slot_].arena_used + align - 1) & ~(align - 1);
    if (offset + size > kArenaSize) {
        flush();
        cmd();
        offset = 0;
    }
    Slot& s = slots_[slot_];
    s.arena_used = offset + size;
    gpu = dkMemBlockGetGpuAddr(s.arena) + offset;
    return static_cast<uint8_t*>(dkMemBlockGetCpuAddr(s.arena)) + offset;
}

// Submits what was recorded and returns its value; never waits for the GPU except to reuse a slot it has
// not finished with.
uint64_t DkRenderer::flush() {
    const host::nx::RcScope rc_scope_(host::nx::kRcFlush); // S2-V
    if (!recording_ && write_back_targets_.empty()) { // S3-AC
        ++empty_flushes_;
        if (skip_empty_flush_) return submitted_;
    }
    const auto t0 = std::chrono::steady_clock::now();
    DkCmdBuf c = cmd();
    Slot& s = slots_[slot_];
    const uint64_t value = submitted_ + 1;
    if (!write_back_targets_.empty()) copy_write_backs(c, value);
    {
        std::lock_guard lock(fence_mutex_);
        if (timing_) timing_mark(c, kLabelEnd);
        dkCmdBufSignalFence(c, &fences_[value % kFences], true);
        dkQueueSubmitCommands(queue_, dkCmdBufFinishList(c));
        dkQueueFlush(queue_); // fills in the fence
    }
    host::nx::ft(host::nx::kFtDkFlush, static_cast<uint32_t>(value));
    submitted_ = value;
    s.value = value;
    slot_ = (slot_ + 1) % kSlots;
    recording_ = false;
    since_kick_ = 0;
    ++flushes_;
    flush_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return value;
}

// (Retirement thread, and begin_slot.) The fence of `value` is rewritten only by submission value + kFences,
// which needs a free slot, so value + kFences - kSlots finished first, and with it `value` (the queue runs in
// order): if completed_ shows it finished, the fence is not read.
void DkRenderer::wait_for(uint64_t value) {
    if (value == 0 || completed_.load() >= value) return;
    DkFence fence;
    {
        std::lock_guard lock(fence_mutex_);
        fence = fences_[value % kFences];
    }
    const DkResult r = dkFenceWait(&fence, 10'000'000'000ll);
    if (r != DkResult_Success) ring_dump();
    if (r != DkResult_Success) fatal("deko3d: the GPU did not finish submission %llu (%d)", static_cast<unsigned long long>(value),
                                     static_cast<int>(r));
    uint64_t seen = completed_.load();
    while (seen < value && !completed_.compare_exchange_weak(seen, value)) {
    }
}

// F2.5j: at the end of a submission, the small colour targets it wrote, copied by the GPU to staging buffers (rows of
// pitch elements, linear); retired() tiles them into guest memory once the submission `value` finished.
void DkRenderer::copy_write_backs(DkCmdBuf c, uint64_t value) {
    nx_barrier(c, DkBarrier_Fragments, 0); // their rendering done
    const DkGpuAddr base = dkMemBlockGetGpuAddr(write_back_mem_);
    std::lock_guard lock(write_back_mutex_);
    for (Target* t : write_back_targets_) {
        t->write_back_queued = false;
        const uint32_t bytes = t->pitch * t->height * t->f.bytes;
        if (!guest_memory_committed(t->address, bytes)) continue;
        const bool big = bytes > kWriteBackBytes; // G147 c: a target the title reads while PAINT is open
        if (big && cpu_read_mem_ == nullptr) {
            cpu_read_mem_ = make_block(kCpuReadStaging * kCpuReadBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
                                       nullptr);
            if (cpu_read_mem_ != nullptr) {
                for (uint32_t i = kCpuReadStaging; i-- > 0;) cpu_read_free_.push_back(i);
            }
            std::fprintf(stderr, "ttt2: deko3d: write-back staging for targets the title reads (G147 c, PAINT): %u x %u KiB %s\n",
                         kCpuReadStaging, kCpuReadBytes >> 10, cpu_read_mem_ != nullptr ? "made" : "NOT made (no memory)");
        }
        std::vector<uint32_t>& free_list = big ? cpu_read_free_ : write_back_free_;
        if (free_list.empty()) {
            ++write_backs_skipped_;
            continue;
        }
        const uint32_t staging = free_list.back();
        free_list.pop_back();
        flush_pending_copy(c, t);
        DkImageView view;
        dkImageViewDefaults(&view, &t->image);
        const DkImageRect rect = {0, 0, 0, t->pitch, t->height, 1};
        const DkCopyBuf to = {big ? dkMemBlockGetGpuAddr(cpu_read_mem_) + uint64_t{staging} * kCpuReadBytes
                                  : base + uint64_t{staging} * kWriteBackBytes,
                              0, 0};
        dkCmdBufCopyImageToBuffer(c, &view, &rect, &to, 0);
        write_backs_.push_back(
            {value, staging, t->address, t->base_reg, t->tile_mode, t->f.bytes * 8, t->pitch, t->height, big});
        ++write_backs_copied_;
        if (big && cpu_read_reported_ < 40) {
            ++cpu_read_reported_;
            std::fprintf(stderr, "ttt2: deko3d: write-back (G147 c, PAINT) of target 0x%08X %ux%u format 0x%03X tile mode %u (frame %llu)\n",
                         t->address, t->pitch, t->height, t->format, t->tile_mode,
                         static_cast<unsigned long long>(frame_number_));
        }
        if (write_backs_reported_ < 40) {
            ++write_backs_reported_;
            std::fprintf(stderr, "ttt2: deko3d: write-back (F2.5j) of target 0x%08X %ux%u format 0x%03X tile mode %u\n",
                         t->address, t->pitch, t->height, t->format, t->tile_mode);
        }
    }
    if (lazy_barrier_) {
        for (const Target* t : write_back_targets_) mark_copy(t);
        write_back_targets_.clear();
    } else {
        write_back_targets_.clear();
        // Later draws may render into the targets these copies read.
        nx_barrier(c, DkBarrier_Full, 0);
    }
}

// (Retirement thread.) The write-backs of the submissions up to `value`, tiled into guest memory; the GPU reads
// guest memory through its own mapping, so the CPU's lines are cleaned too.
void DkRenderer::retired(uint64_t value) {
    if (write_back_mem_ == nullptr) return;
    auto* base = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(write_back_mem_));
    for (;;) {
        WriteBack w;
        uint8_t* data = nullptr;
        {
            std::lock_guard lock(write_back_mutex_);
            if (write_backs_.empty() || write_backs_.front().value > value) return;
            w = write_backs_.front();
            write_backs_.pop_front();
            data = w.big ? static_cast<uint8_t*>(dkMemBlockGetCpuAddr(cpu_read_mem_)) + size_t{w.staging} * kCpuReadBytes
                         : base + size_t{w.staging} * kWriteBackBytes;
        }
        const uint32_t bytes = w.pitch * w.height * (w.bpp / 8);
        armDCacheFlush(data, bytes); // (stale lines of earlier reads of this staging buffer)
        TiledLevel level{};
        level.data = guest_pointer(w.address);
        level.base256b = w.base_reg;
        level.tile_mode = w.tile_mode;
        level.bpp = w.bpp;
        level.pitch = w.pitch;
        level.height = w.height;
        level.slices = 1;
        level.samples = 1;
        tile(level, w.pitch, w.height, 0, 1, data);
        host::nx::flush_guest_dcache(w.address, bytes);
        std::lock_guard lock(write_back_mutex_);
        (w.big ? cpu_read_free_ : write_back_free_).push_back(w.staging);
        ++write_backs_done_;
    }
}

// F2.5i: right after a draw into a block target (recorded in `c`): its constants and target, copied by the GPU.
void DkRenderer::block_probe(DkCmdBuf c, const Target& t, const Registers& regs, const latte::abi::DrawConstants& dc,
                             const DkViewport& vp, const DkScissor& sc, uint64_t ps) {
    if (block_probe_mem_ == nullptr) {
        block_probe_mem_ = make_block(kBlockProbeMemory, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached, nullptr);
        mkdir(kBlocksDir, 0777);
        if (block_probe_mem_ == nullptr) {
            report_once("F2.5i: no memory for the block probe (off)", kBlockProbeMemory);
            block_probe_on_ = false;
            return;
        }
    }
    BlockProbe p;
    p.bytes = t.pitch * t.height * t.f.bytes;
    const uint32_t need = kBlockProbeTargetAt + ((p.bytes + 255) & ~255u);
    if (block_probe_used_ + need > kBlockProbeMemory) {
        block_probes_made_ = kBlockProbes; // (no room: the probe ends here)
        return;
    }
    p.at = block_probe_used_;
    block_probe_used_ += need;
    p.index = block_probes_made_++;
    p.submission = submitted_ + 1;
    p.frame = frame_number_;
    p.ps = ps;
    p.target = t.address;
    p.pitch = t.pitch;
    p.height = t.height;
    p.format = t.format;
    p.vp = vp;
    p.sc = sc;
    for (uint32_t i = 0; i < 7; ++i) p.tex0[i] = regs[kResourceBase + (resource::kPsTexture * resource::kWords + i) * 4];
    const DkGpuAddr out = dkMemBlockGetGpuAddr(block_probe_mem_) + p.at;
    const DkGpuAddr m2 = dkMemBlockGetGpuAddr(mem2_), m1 = dkMemBlockGetGpuAddr(mem1_);
    nx_barrier(c, DkBarrier_Fragments, 0); // the draw's writes done
    // Each bank's first 256 bytes as the GPU reads them now (after the draw that read them), and as the CPU has them.
    const auto bank = [&](const latte::abi::Buffer& b, uint32_t guest, uint32_t at, uint32_t from, uint32_t* cpu,
                          uint32_t words, uint32_t& size) {
        size = b.size;
        if (b.size == 0 || guest == 0) return;
        const DkGpuAddr src = (b.address_hi == deko_abi::kRegionMem2 ? m2 : m1) + b.address_lo;
        dkCmdBufCopyBuffer(c, src, out + at, std::min<uint32_t>(b.size, 256));
        if (b.size >= from + words * 4) std::memcpy(cpu, guest_pointer(guest + from), words * 4);
    };
    p.ps_bank = regs[reg::SQ_ALU_CONST_CACHE_PS_0 + 4 * 4] << 8;
    p.vs_bank = regs[reg::SQ_ALU_CONST_CACHE_VS_0 + 2 * 4] << 8;
    bank(dc.ps_cb[4], p.ps_bank, 0, 0, p.ps_cpu, 4, p.ps_bank_size);
    bank(dc.vs_cb[2], p.vs_bank, 256, 128, p.vs_cpu, 16, p.vs_bank_size);
    DkImageView view;
    dkImageViewDefaults(&view, &t.image);
    const DkImageRect rect = {0, 0, 0, t.pitch, t.height, 1};
    const DkCopyBuf to = {out + kBlockProbeTargetAt, 0, 0};
    dkCmdBufCopyImageToBuffer(c, &view, &rect, &to, 0);
    block_probes_.push_back(p);
}

// F2.5i: the probes whose submissions finished: to the log and logs/blocks/.
void DkRenderer::block_probe_harvest() {
    const uint64_t done = completed_.load();
    auto* mem = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(block_probe_mem_));
    const auto f32 = [](uint32_t w) { return std::bit_cast<float>(__builtin_bswap32(w)); }; // (guest words: big-endian)
    size_t kept = 0;
    for (size_t i = 0; i < block_probes_.size(); ++i) {
        const BlockProbe& p = block_probes_[i];
        if (p.submission > done) {
            block_probes_[kept++] = p;
            continue;
        }
        uint8_t* at = mem + p.at;
        armDCacheFlush(at, kBlockProbeTargetAt + p.bytes); // (stale lines of the CPU's earlier reads)
        uint32_t gpu_ps[4], gpu_vs[16];
        std::memcpy(gpu_ps, at, sizeof gpu_ps);
        std::memcpy(gpu_vs, at + 256 + 128, sizeof gpu_vs);
        const TexResource r = decode_resource(p.tex0);
        std::fprintf(stderr,
                     "ttt2: deko3d: block probe %02u frame %llu ps %016llX target 0x%08X %ux%u format 0x%03X; viewport %.1f,%.1f "
                     "%.1fx%.1f scissor %u,%u %ux%u; tex0 0x%08X %ux%u format 0x%03X levels %u-%u\n",
                     p.index, static_cast<unsigned long long>(p.frame), static_cast<unsigned long long>(p.ps), p.target,
                     p.pitch, p.height, p.format, p.vp.x, p.vp.y, p.vp.width, p.vp.height, p.sc.x, p.sc.y, p.sc.width,
                     p.sc.height, r.base, r.width, r.height, r.format, r.base_level, r.last_level);
        std::fprintf(stderr,
                     "ttt2: deko3d: block probe %02u   PS bank 4 at 0x%08X (%u bytes) vec4 0: CPU %g %g %g %g, GPU %g %g %g %g%s "
                     "(raw CPU %08X %08X %08X %08X)\n",
                     p.index, p.ps_bank, p.ps_bank_size, f32(p.ps_cpu[0]), f32(p.ps_cpu[1]), f32(p.ps_cpu[2]), f32(p.ps_cpu[3]),
                     f32(gpu_ps[0]), f32(gpu_ps[1]), f32(gpu_ps[2]), f32(gpu_ps[3]),
                     std::memcmp(p.ps_cpu, gpu_ps, sizeof gpu_ps) ? "  DIFFERENT" : "", p.ps_cpu[0], p.ps_cpu[1], p.ps_cpu[2],
                     p.ps_cpu[3]);
        for (uint32_t v = 0; v < 4; ++v) {
            const uint32_t* cw = p.vs_cpu + v * 4;
            const uint32_t* gw = gpu_vs + v * 4;
            std::fprintf(stderr,
                         "ttt2: deko3d: block probe %02u   VS bank 2 at 0x%08X (%u bytes) vec4 %u: CPU %g %g %g %g, GPU %g %g %g %g%s\n",
                         p.index, p.vs_bank, p.vs_bank_size, 8 + v, f32(cw[0]), f32(cw[1]), f32(cw[2]), f32(cw[3]), f32(gw[0]),
                         f32(gw[1]), f32(gw[2]), f32(gw[3]), std::memcmp(cw, gw, 16) ? "  DIFFERENT" : "");
        }
        char path[160];
        std::snprintf(path, sizeof path, "%s/%02u_%08X_%ux%u_%03X.raw", kBlocksDir, p.index, p.target, p.pitch, p.height,
                      p.format);
        if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(at + kBlockProbeTargetAt, 1, p.bytes, f);
            std::fclose(f);
        }
    }
    block_probes_.resize(kept);
}

// F2.5k: right after a level copy into a compressed texture (recorded in `c`): the source target and the texture's
// level, both as blocks, copied by the GPU to mip_check_mem_ (two halves of `need`).
void DkRenderer::mip_check(DkCmdBuf c, const Target& src, const Texture& t, const TexResource& r, uint32_t level,
                           uint32_t cw, uint32_t ch, const DkImageRect& texels) {
    if (mip_check_mem_ == nullptr) {
        mip_check_mem_ = make_block(kMipCheckMemory, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached, nullptr);
        mkdir(kBlocksDir, 0777);
        if (mip_check_mem_ == nullptr) {
            report_once("F2.5k: no memory for the level copy check (off)", kMipCheckMemory);
            mip_check_on_ = false;
            return;
        }
    }
    MipCheck p;
    p.block = t.f.bytes;
    p.bytes = cw * ch * t.f.bytes;
    const uint32_t half = (p.bytes + 255) & ~255u;
    if (mip_check_used_ + 2 * half > kMipCheckMemory) {
        mip_checks_made_ = kMipChecks; // (no room: the check ends here)
        return;
    }
    p.at = mip_check_used_;
    mip_check_used_ += 2 * half;
    p.index = mip_checks_made_++;
    p.submission = submitted_ + 1;
    p.frame = frame_number_;
    p.level = level;
    p.cw = cw;
    p.ch = ch;
    p.texture = r.base;
    p.width = r.width;
    p.height = r.height;
    p.tex_format = r.format;
    p.target = src.address;
    p.pitch = src.pitch;
    p.theight = src.height;
    p.format = src.format;
    const DkGpuAddr out = dkMemBlockGetGpuAddr(mip_check_mem_) + p.at;
    nx_barrier(c, DkBarrier_Full, 0); // the level copy done
    DkImageView sv, tv;
    dkImageViewDefaults(&sv, &src.image);
    dkImageViewDefaults(&tv, &t.image);
    tv.mipLevelOffset = static_cast<uint8_t>(level);
    const DkImageRect blocks = {0, 0, 0, cw, ch, 1};
    const DkCopyBuf a = {out, cw * t.f.bytes, p.bytes}, b = {out + half, cw * t.f.bytes, p.bytes};
    dkCmdBufCopyImageToBuffer(c, &sv, &blocks, &a, 0);
    dkCmdBufCopyImageToBuffer(c, &tv, &texels, &b, 0);
    mip_checks_.push_back(p);
}

// F2.5k: the checks whose submissions finished: to the log, and the first pairs that differ to logs/blocks/.
void DkRenderer::mip_check_harvest() {
    const uint64_t done = completed_.load();
    auto* mem = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(mip_check_mem_));
    size_t kept = 0;
    for (size_t i = 0; i < mip_checks_.size(); ++i) {
        const MipCheck& p = mip_checks_[i];
        if (p.submission > done) {
            mip_checks_[kept++] = p;
            continue;
        }
        const uint32_t half = (p.bytes + 255) & ~255u;
        uint8_t* a = mem + p.at;
        uint8_t* b = a + half;
        armDCacheFlush(a, 2 * half); // (stale lines of the CPU's earlier reads)
        const uint32_t n = p.bytes / p.block;
        uint32_t differ = 0, first = 0, zero_a = 0, zero_b = 0;
        static const uint8_t kZero[16] = {};
        for (uint32_t k = 0; k < n; ++k) {
            const uint8_t* x = a + k * p.block;
            const uint8_t* y = b + k * p.block;
            if (std::memcmp(x, y, p.block) != 0 && differ++ == 0) first = k;
            zero_a += std::memcmp(x, kZero, p.block) == 0;
            zero_b += std::memcmp(y, kZero, p.block) == 0;
        }
        if (differ) ++mip_checks_bad_;
        char result[96];
        if (differ) {
            std::snprintf(result, sizeof result, "DIFFERENT: %u of %u blocks (first at %u,%u)", differ, n, first % p.cw,
                          first / p.cw);
        } else {
            std::snprintf(result, sizeof result, "same (%u blocks)", n);
        }
        std::fprintf(stderr,
                     "ttt2: deko3d: level copy check %03u frame %llu: texture 0x%08X %ux%u format 0x%03X level %u from target "
                     "0x%08X %ux%u format 0x%03X (%ux%u blocks): %s; zero blocks: target %u, texture %u\n",
                     p.index, static_cast<unsigned long long>(p.frame), p.texture, p.width, p.height, p.tex_format, p.level,
                     p.target, p.pitch, p.theight, p.format, p.cw, p.ch, result, zero_a, zero_b);
        if (differ && mip_check_files_ < kMipCheckFiles) { // (decode_blocks.py reads both)
            ++mip_check_files_;
            for (int side = 0; side < 2; ++side) {
                char path[160];
                std::snprintf(path, sizeof path, "%s/m%03u_L%u%s_%08X_%ux%u_%03X.raw", kBlocksDir, p.index, p.level,
                              side ? "texture" : "target", p.target, p.cw, p.ch, p.format);
                if (FILE* f = std::fopen(path, "wb")) {
                    std::fwrite(side ? b : a, 1, p.bytes, f);
                    std::fclose(f);
                }
            }
        }
        if (p.index + 1 == kMipChecks) {
            std::fprintf(stderr, "ttt2: deko3d: level copy check (F2.5k) done: %u of %u differ\n", mip_checks_bad_,
                         mip_checks_made_);
        }
    }
    mip_checks_.resize(kept);
}

void DkRenderer::ring_dump() {
    std::fprintf(stderr, "ttt2: deko3d: draws and block copies of the submissions not known to be finished (from %llu on; submitted %llu; in order)\n",
                 static_cast<unsigned long long>(completed_.load() + 1), static_cast<unsigned long long>(submitted_));
    const uint32_t n = ring_next_;
    for (uint32_t i = 0; i < kRing; ++i) {
        const RingEntry& e = ring_[(n + i) % kRing];
        if (e.submission == 0 || e.submission <= completed_.load()) continue;
        if (e.vs == 0) {
            std::fprintf(stderr, "ttt2: ring: sub %llu block copy texture 0x%08X level %u from target 0x%08X, %ux%u blocks, %u bytes at gpu 0x%llX\n",
                         static_cast<unsigned long long>(e.submission), e.texture_address, e.texture_level, e.target,
                         e.count >> 16, e.count & 0xFFFF, e.copy_bytes, static_cast<unsigned long long>(e.copy_gpu));
            continue;
        }
        std::fprintf(stderr, "ttt2: ring: sub %llu draw vs %016llx ps %016llx target 0x%08X count %u ubo banks vs %X ps %X\n",
                     static_cast<unsigned long long>(e.submission), static_cast<unsigned long long>(e.vs),
                     static_cast<unsigned long long>(e.ps), e.target, e.count, e.banks[0][0], e.banks[1][0]);
        for (int st = 0; st < 2; ++st) {
            for (int b = 0; b < 8; ++b) {
                if (e.bank_addr[st][b]) {
                    std::fprintf(stderr, "ttt2: ring:    %s bank %d gpu 0x%llX size %u\n", st ? "ps" : "vs", b,
                                 static_cast<unsigned long long>(e.bank_addr[st][b]), e.bank_size[st][b]);
                }
            }
        }
    }
    std::fprintf(stderr, "ttt2: ring: guest memory for the GPU: MEM2 0x%llX (%u MiB), MEM1 0x%llX\n",
                 static_cast<unsigned long long>(dkMemBlockGetGpuAddr(mem2_)), (layout::kMem2End - layout::kMem2Base) >> 20,
                 static_cast<unsigned long long>(dkMemBlockGetGpuAddr(mem1_)));
}

// ----------------------------------------------------------------- images and targets

bool DkRenderer::create_image(DkImage& image, DkImageFormat format, uint32_t width, uint32_t height, uint32_t flags,
                              ImageAlloc* mem) {
    DkImageLayoutMaker lm;
    dkImageLayoutMakerDefaults(&lm, device_);
    lm.flags = flags;
    lm.format = format;
    lm.dimensions[0] = std::max(width, 1u);
    lm.dimensions[1] = std::max(height, 1u);
    return create_image(image, lm, mem);
}

bool DkRenderer::create_image(DkImage& image, const DkImageLayoutMaker& lm, ImageAlloc* mem) {
    const host::nx::RcScope rc_scope_(host::nx::kRcImageAlloc); // S2-V
    const uint32_t width = lm.dimensions[0], height = lm.dimensions[1];
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &lm);
    const uint32_t align = std::max<uint32_t>(dkImageLayoutGetAlignment(&layout), 1);
    const uint32_t size = static_cast<uint32_t>(dkImageLayoutGetSize(&layout));
    ImageAlloc a;
    if (!alloc_image(size, align, a)) {
        // F2.5s: out of memory for another block: what was not used lately goes, and once more.
        if (!evicting_) {
            ++evictions_urgent_;
            evict_images(kEvictUrgentFrames, 0);
        }
        if (!alloc_image(size, align, a)) {
            std::fprintf(stderr, "ttt2: deko3d: no memory for a %ux%u image (%llu MiB of images, %llu MiB in use)\n", width,
                         height, static_cast<unsigned long long>(image_bytes_ >> 20),
                         static_cast<unsigned long long>(image_live_bytes_ >> 20));
            return false;
        }
    }
    dkImageInitialize(&image, &layout, image_blocks_[a.block].mem, a.offset);
    if (mem != nullptr) *mem = a;
    return true;
}

// F2.5s: first fit over the free ranges of the blocks; a new block when none fits.
bool DkRenderer::alloc_image(uint32_t size, uint32_t align, ImageAlloc& a) {
    const host::nx::RcScope rc_scope_(host::nx::kRcImageAlloc); // S2-V
    const auto carve = [&](uint32_t index) {
        ImageBlock& b = image_blocks_[index];
        for (auto it = b.free.begin(); it != b.free.end(); ++it) {
            const uint64_t start = (uint64_t{it->first} + align - 1) / align * align;
            const uint64_t end = uint64_t{it->first} + it->second;
            if (start + size > end) continue;
            const uint32_t range = it->first;
            b.free.erase(it);
            if (start > range) b.free.emplace(range, static_cast<uint32_t>(start - range));
            if (start + size < end) b.free.emplace(static_cast<uint32_t>(start + size), static_cast<uint32_t>(end - start - size));
            a = {index, static_cast<uint32_t>(start), size};
            b.live += size;
            image_live_bytes_ += size;
            return true;
        }
        return false;
    };
    for (uint32_t i = 0; i < image_blocks_.size(); ++i) {
        if (image_blocks_[i].mem != nullptr && carve(i)) return true;
    }
    const uint32_t bytes = std::max(kImagePoolBlock, (size + DK_MEMBLOCK_ALIGNMENT - 1) & ~(DK_MEMBLOCK_ALIGNMENT - 1));
    DkMemBlock m = make_block(bytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, nullptr);
    if (m == nullptr) return false;
    uint32_t index = 0;
    while (index < image_blocks_.size() && image_blocks_[index].mem != nullptr) ++index;
    if (index == image_blocks_.size()) image_blocks_.emplace_back();
    ImageBlock& b = image_blocks_[index];
    b.mem = m;
    b.size = bytes;
    b.live = 0;
    b.free.clear();
    b.free.emplace(0, bytes);
    image_bytes_ += bytes;
    return carve(index);
}

// Build 7 (G136): TTT2_NX_IMAGE_PREALLOC=<blocks> (default 4 = 256 MiB; 0 = as before) made now, kept when empty.
void DkRenderer::prealloc_image_blocks() {
    uint32_t want = 4;
    if (const char* v = std::getenv("TTT2_NX_IMAGE_PREALLOC")) want = static_cast<uint32_t>(std::atoi(v));
    want = std::min<uint32_t>(want, 8);
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t made = 0;
    for (; made < want; ++made) {
        DkMemBlock m = make_block(kImagePoolBlock, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, nullptr);
        if (m == nullptr) break;
        ImageBlock& b = image_blocks_.emplace_back();
        b.mem = m;
        b.size = kImagePoolBlock;
        b.kept = true;
        b.free.emplace(0, kImagePoolBlock);
        image_bytes_ += kImagePoolBlock;
    }
    std::fprintf(stderr, "ttt2: deko3d: TTT2_NX_IMAGE_PREALLOC: %u of %u image blocks of %u MiB made at start (%.1f ms)\n", made,
                 want, kImagePoolBlock >> 20,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// F2.5s: the range goes back to its block (joined to its neighbours); an empty block is destroyed. Only for images no
// submission in flight reads (unused for at least kEvictUrgentFrames).
void DkRenderer::free_image(ImageAlloc& a) {
    if (a.block >= image_blocks_.size() || image_blocks_[a.block].mem == nullptr) return;
    ImageBlock& b = image_blocks_[a.block];
    uint32_t offset = a.offset, size = a.size;
    auto next = b.free.lower_bound(offset);
    if (next != b.free.end() && offset + size == next->first) {
        size += next->second;
        next = b.free.erase(next);
    }
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == offset) {
            offset = prev->first;
            size += prev->second;
            b.free.erase(prev);
        }
    }
    b.free.emplace(offset, size);
    b.live -= a.size;
    image_live_bytes_ -= a.size;
    a = {};
    if (b.live == 0 && !b.kept) {
        dkMemBlockDestroy(b.mem);
        image_bytes_ -= b.size;
        b = {};
        ++freed_blocks_;
    }
}

void DkRenderer::evict_images(uint64_t min_age, uint64_t goal) {
    const host::nx::RcScope rc_scope_(host::nx::kRcEvict); // S2-V
    if (frame_number_ < min_age) return;
    evicting_ = true;
    const uint64_t before = frame_number_ - min_age; // last used before this frame
    struct Candidate {
        uint64_t frame;
        Target* target;
        Texture* texture;
    };
    std::vector<Candidate> c;
    for (auto& t : targets_) {
        if (!t->evicted && t->mem.block != ~0u && t->used_frame < before) c.push_back({t->used_frame, t.get(), nullptr});
    }
    for (auto& [key, t] : textures_) {
        if (keep_gpu_tex_ && t->gpu_made) continue; // b10: its blocks cannot be made again from memory
        if (t->made && t->mem.block != ~0u && t->last_frame < before) c.push_back({t->last_frame, nullptr, t.get()});
    }
    std::sort(c.begin(), c.end(), [](const Candidate& a, const Candidate& b) { return a.frame < b.frame; });
    std::vector<const Target*> gone;
    for (const Candidate& e : c) {
        if (goal != 0 && image_live_bytes_ <= goal) break;
        if (e.target != nullptr) {
            Target& t = *e.target;
            evicted_bytes_ += t.mem.size;
            free_image(t.mem);
            if (t.fxaa_descriptor != 0) {
                free_descriptor(t.fxaa_descriptor);
                t.fxaa_descriptor = 0;
            }
            t.evicted = true;
            t.written = t.overwritten = 0; // nothing newer than memory: no texture finds it
            if (scan_source_ == &t) scan_source_ = nullptr;
            if (shadow_blur_target_ == &t) {
                shadow_blur_target_ = nullptr;
                shadow_blur_dim_ = 0;
            }
            gone.push_back(&t);
            ++evicted_targets_;
        } else {
            Texture& t = *e.texture;
            evicted_bytes_ += t.mem.size;
            free_image(t.mem);
            free_descriptor(t.descriptor);
            t.descriptor = 0;
            t.made = t.loaded = t.level0_only = false;
            t.dirty = true;
            t.hash = 0;
            t.copied_from = nullptr;
            t.copied_at = 0;
            ++evicted_textures_;
        }
    }
    if (!gone.empty()) { // the views of those targets in the textures
        std::sort(gone.begin(), gone.end());
        const auto is_gone = [&](const Target* p) { return std::binary_search(gone.begin(), gone.end(), p); };
        for (auto& [key, t] : textures_) {
            for (size_t i = 0; i < t->aliases.size();) {
                if (is_gone(t->aliases[i].target)) {
                    free_descriptor(t->aliases[i].descriptor);
                    t->aliases[i] = t->aliases.back();
                    t->aliases.pop_back();
                } else {
                    ++i;
                }
            }
            if (t->alias != nullptr && is_gone(t->alias)) {
                t->alias = nullptr;
                t->alias_descriptor = 0;
            }
        }
    }
    evicting_ = false;
}

// P8b: initialize fresh color target memory (and HwCompression metadata) to clean black (or white for
// shadow-off mask) so edge padding never leaks uninitialized green VRAM artifacts when downscaling (360p/480p).
void DkRenderer::clear_new_color_target(const Target& t, float r, float g, float b, float a) {
    if (t.integer) return;
    DkCmdBuf c = cmd();
    flush_pending_copy(c, &t);
    DkImageView view;
    dkImageViewDefaults(&view, &t.image);
    const DkImageView* col = &view;
    dkCmdBufBindRenderTargets(c, &col, 1, nullptr);
    const DkScissor all = {0, 0, t.img_w, t.img_h};
    dkCmdBufSetScissors(c, 0, &all, 1);
    dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, r, g, b, a);
    nx_barrier(c, DkBarrier_Fragments, 0);
    state_.rt_valid = false;
    state_.has_sc = false;
}

void DkRenderer::clear_new_depth_target(const Target& t, float depth) {
    DkCmdBuf c = cmd();
    flush_pending_copy(c, &t);
    DkImageView view;
    dkImageViewDefaults(&view, &t.image);
    dkCmdBufBindRenderTargets(c, nullptr, 0, &view);
    const DkScissor all = {0, 0, t.img_w, t.img_h};
    dkCmdBufSetScissors(c, 0, &all, 1);
    dkCmdBufClearDepthStencil(c, true, depth, 0, 0);
    nx_barrier(c, DkBarrier_Fragments, 0);
    state_.rt_valid = false;
    state_.has_sc = false;
}

// F2.5s: an evicted target in use again: a new image (its old contents are gone, as after a CPU write).
bool DkRenderer::remake_target(Target& t) {
    const uint32_t flags = t.depth ? (DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine)
                                   : color_target_flags(t.write_back || cpu_readable(t), t.integer, t.img_w, t.img_h);
    if (!create_image(t.image, t.f.format, t.img_w, t.img_h, flags, &t.mem)) {
        return false;
    }
    t.evicted = false;
    t.write_back_queued = false;
    if (!t.depth) clear_new_color_target(t);
    else if (depth_part_on_ && !t.part_copy) clear_new_depth_target(t, 1.0f); // G147 b (its edge: never garbage)
    return true;
}

Target* DkRenderer::color_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg) {
    const uint32_t tile_mode = (info_reg >> 8) & 0xF;
    const uint32_t address = strip_swizzle(base_reg << 8, tile_mode);
    const uint32_t format = dk::color_buffer_surface_format(info_reg);
    const uint32_t pitch = ((size_reg & 0x3FF) + 1) * 8;
    const uint32_t height = (((size_reg >> 10) & 0xFFFFF) + 1) * 64 / pitch;
    const float want_scale = (shadow_mode_ == 4 && is_mem1_shadow_addr_dim(address, pitch, height))
                                 ? (256.0f / static_cast<float>(pitch))
                                 : (is_scalable_target(pitch, height, res_scale_) ? res_scale_ : 1.0f);
    if (const auto it = targets_at_.find(address); it != targets_at_.end()) { // F2.5s: by address
        for (Target* t : it->second) {
            if (!t->depth && t->format == format && t->pitch == pitch && t->height == height &&
                std::fabs(t->scale - want_scale) < 0.001f) {
                if (t->evicted && !remake_target(*t)) return nullptr;
                t->base_reg = base_reg;
                t->used_frame = frame_number_;
                return t;
            }
        }
    }
    const dk::Format f = dk::color_format(format);
    if (f.format == DkImageFormat_None) {
        report_once("unsupported color buffer format", format);
        return nullptr;
    }
    auto t = std::make_unique<Target>();
    t->address = address;
    t->format = format;
    t->pitch = pitch;
    t->height = height;
    t->scale = want_scale;
    t->img_w = scaled_dim(pitch, want_scale);
    t->img_h = scaled_dim(height, want_scale);
    t->tile_mode = tile_mode;
    t->base_reg = base_reg;
    t->f = f;
    // F2.5j: small ones go back to guest memory (deko3d's colour formats keep the GX2 component order).
    t->write_back = (want_scale == 1.0f) && uint64_t{pitch} * height * f.bytes <= kWriteBackBytes;
    if (want_scale == 1.0f && uint64_t{pitch} * height * f.bytes <= kCpuReadBytes) { // G147 c
        t->write_back_bytes = pitch * height * f.bytes;
    }
    const uint32_t type = (format >> 8) & 0xF;
    t->integer = type == gx2::surface_format::kTypeUint || type == gx2::surface_format::kTypeSint;
    if (!create_image(t->image, f.format, t->img_w, t->img_h,
                      color_target_flags(t->write_back || cpu_readable(*t), t->integer, t->img_w, t->img_h), &t->mem)) {
        return nullptr;
    }
    clear_new_color_target(*t);
    t->used_frame = frame_number_;
    targets_at_[address].push_back(t.get());
    target_bloom_add(address);
    index_target_pages(t.get());
    targets_.push_back(std::move(t));
    return targets_.back().get();
}

Target* DkRenderer::depth_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg) {
    const uint32_t tile_mode = (info_reg >> 15) & 0xF;
    const uint32_t address = strip_swizzle(base_reg << 8, tile_mode);
    const uint32_t format = dk::depth_buffer_surface_format(info_reg);
    const uint32_t pitch = ((size_reg & 0x3FF) + 1) * 8;
    const uint32_t height = (((size_reg >> 10) & 0xFFFFF) + 1) * 64 / pitch;
    const float want_scale = (shadow_mode_ == 4 && is_mem1_shadow_addr_dim(address, pitch, height))
                                 ? (256.0f / static_cast<float>(pitch))
                                 : (is_scalable_target(pitch, height, res_scale_) ? res_scale_ : 1.0f);
    if (const auto it = targets_at_.find(address); it != targets_at_.end()) { // F2.5s: by address
        for (Target* t : it->second) {
            if (t->depth && t->format == format && t->pitch == pitch && t->height == height &&
                std::fabs(t->scale - want_scale) < 0.001f) {
                if (t->evicted && !remake_target(*t)) return nullptr;
                t->used_frame = frame_number_;
                return t;
            }
        }
    }
    const dk::Format f = dk::depth_format(format);
    if (f.format == DkImageFormat_None) {
        report_once("unsupported depth buffer format", format);
        return nullptr;
    }
    auto t = std::make_unique<Target>();
    t->address = address;
    t->format = format;
    t->pitch = pitch;
    t->height = height;
    t->scale = want_scale;
    t->img_w = scaled_dim(pitch, want_scale);
    t->img_h = scaled_dim(height, want_scale);
    t->tile_mode = tile_mode;
    t->depth = true;
    t->f = f;
    // F2.5l: also a 2D engine image, for convert_depth (the flag only lifts the debug checks: same layout, no compression).
    const uint32_t depth_flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine |
                                 (depth_compression_ ? uint32_t{DkImageFlags_HwCompression} : 0u); // G142 c
    if (!create_image(t->image, f.format, t->img_w, t->img_h, depth_flags, &t->mem)) {
        return nullptr;
    }
    if (depth_part_on_) clear_new_depth_target(*t, 1.0f); // G147 b: the edge the title never renders is not garbage
    t->used_frame = frame_number_;
    targets_at_[address].push_back(t.get());
    target_bloom_add(address);
    index_target_pages(t.get());
    targets_.push_back(std::move(t));
    return targets_.back().get();
}

// G147 b: the part (width x height, at the top left) of depth buffer `d`, in an image of its own, copied again when
// `d` was rendered into since. The copy engine copies depth images as they are (convert_depth does it with
// compressed ones); the part's image is not compressed.
const Target* DkRenderer::depth_part(const Target* d, uint32_t width, uint32_t height) {
    Target* p = nullptr;
    for (Target* c : d->part_copies) {
        if (c->pitch == width && c->height == height) p = c;
    }
    if (p == nullptr) {
        auto t = std::make_unique<Target>();
        t->address = d->address;
        t->format = d->format;
        t->pitch = width;
        t->height = height;
        t->scale = d->scale;
        t->img_w = std::min(scaled_dim(width, d->scale), d->img_w);
        t->img_h = std::min(scaled_dim(height, d->scale), d->img_h);
        t->tile_mode = d->tile_mode;
        t->depth = true;
        t->part_copy = true;
        t->f = d->f;
        if (!create_image(t->image, t->f.format, t->img_w, t->img_h,
                          DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine, &t->mem)) {
            return nullptr;
        }
        p = t.get();
        targets_.push_back(std::move(t));
        const_cast<Target*>(d)->part_copies.push_back(p);
        if (depth_parts_reported_ < 40) {
            ++depth_parts_reported_;
            std::fprintf(stderr,
                         "ttt2: deko3d: depth 0x%08X %ux%u format %u read as a %ux%u texture: its part copied (G147 b, "
                         "frame %llu)\n",
                         d->address, d->pitch, d->height, d->format, width, height,
                         static_cast<unsigned long long>(frame_number_));
        }
    } else if (p->evicted) {
        if (!remake_target(*p)) return nullptr;
        p->copied_written = 0;
    }
    if (p->copied_written != d->written) {
        DkCmdBuf c = cmd();
        flush_pending_copy(c, d);
        flush_pending_copy(c, p);
        nx_barrier(c, DkBarrier_Fragments, 0); // its rendering, and earlier reads of the copy, done
        DkImageView sv, dv;
        dkImageViewDefaults(&sv, &d->image);
        dkImageViewDefaults(&dv, &p->image);
        const DkImageRect rect = {0, 0, 0, p->img_w, p->img_h, 1};
        dkCmdBufCopyImage(c, &sv, &rect, &dv, &rect, 0);
        note_target_read(d);
        mark_copy(d);
        mark_copy(p);
        if (!lazy_barrier_) uploads_pending_ = true; // (full barrier and image invalidation before the next draw)
        p->copied_written = d->written;
        p->written = ++stamp_;
        p->written_frame = frame_number_;
        ++depth_part_copies_;
    }
    p->used_frame = frame_number_;
    return p;
}

// F2.5l: GX2ConvertDepthBufferToTextureSurface. The depth values become a texture the title samples: kept as a depth
// image at the destination address (gpu/vulkan/targets.cpp), which the texture path aliases in place (a depth buffer
// read as a texture). Copied by the 2D engine (depth formats copy as their colour equivalents: Z24S8/ZF32_X24S8 as
// BGRA8/RG32F, ZF32 as R32F, Z16 as R16).
void DkRenderer::convert_depth(const gx2::DepthBuffer& src, const gx2::Surface& dst, uint32_t dst_level,
                               uint32_t dst_slice) {
    const host::nx::RcScope rc_scope_(host::nx::kRcConvertDepth); // S2-V
    ++copies_;
    ++conv_calls_;
    Target* from = depth_target(src);
    if (from == nullptr) {
        ++conv_no_source_;
        return;
    }
    const gx2::SurfaceInfo li = gx2::surface_info(dst, dst_level);
    const uint32_t base = view_address(dst, dst_level) >> 8;
    const uint32_t size = ((li.pitch / 8 - 1) & 0x3FF) | (((li.pitch * li.height / 64 - 1) & 0xFFFFF) << 10);
    uint32_t db_format = 3; // DEPTH_8_24 (db_format_of in gpu/vulkan/targets.cpp)
    switch (uint32_t{dst.format}) {
    case gx2::surface_format::kUnormR16: db_format = 1; break;
    case gx2::surface_format::kFloatR32: db_format = 6; break;
    case gx2::surface_format::kFloatD24S8: db_format = 5; break;
    case gx2::surface_format::kFloatX8X24: db_format = 7; break;
    default: break;
    }
    if (dst_slice != 0) report_once("depth conversion to a slice other than 0, slice", dst_slice);
    Target* to = depth_target(base, size, db_format | ((li.tile_mode & 0xF) << 15));
    if (to == nullptr || to == from) {
        ++conv_same_;
        return;
    }
    const uint32_t width = std::min({uint32_t{src.surface.width}, from->pitch, to->pitch});
    const uint32_t height = std::min({uint32_t{src.surface.height}, from->height, to->height});
    if (width == 0 || height == 0) {
        ++conv_empty_;
        return;
    }
    DkCmdBuf c = cmd();
    flush_pending_copy(c, from);
    flush_pending_copy(c, to);
    nx_barrier(c, DkBarrier_Fragments, 0); // its rendering, and earlier reads of the destination, done
    DkImageView sv, dv;
    dkImageViewDefaults(&sv, &from->image);
    dkImageViewDefaults(&dv, &to->image);
    const DkImageRect srect = {0, 0, 0, std::min(scaled_dim(width, from->scale), from->img_w),
                               std::min(scaled_dim(height, from->scale), from->img_h), 1};
    const DkImageRect drect = {0, 0, 0, std::min(scaled_dim(width, to->scale), to->img_w),
                               std::min(scaled_dim(height, to->scale), to->img_h), 1};
    if (srect.width == drect.width && srect.height == drect.height) {
        dkCmdBufCopyImage(c, &sv, &srect, &dv, &drect, 0);
    } else {
        dkCmdBufBlitImage(c, &sv, &srect, &dv, &drect, 0, 0);
    }
    note_target_read(from);
    mark_copy(from);
    mark_copy(to);
    if (!lazy_barrier_) uploads_pending_ = true; // (full barrier and image invalidation before the next draw)
    to->written = ++stamp_;
    to->written_frame = frame_number_;
    ++conv_copied_;
    ++depth_conversions_;
    if (depth_conversions_reported_ < 20) {
        ++depth_conversions_reported_;
        std::fprintf(stderr,
                     "ttt2: deko3d: convert depth (F2.5l) 0x%08X %ux%u format %u -> 0x%08X %ux%u format 0x%03X "
                     "(as %u, image %u -> %u), %ux%u copied\n",
                     from->address, from->pitch, from->height, from->format, to->address, to->pitch, to->height,
                     uint32_t{dst.format}, to->format, static_cast<uint32_t>(from->f.format),
                     static_cast<uint32_t>(to->f.format), width, height);
    }
}

namespace {

// F2.5m: the registers a colour buffer over level `level` of `s` would have (gpu/vulkan/targets.cpp).
void surface_level_registers(const gx2::Surface& s, uint32_t level, uint32_t& base, uint32_t& size, uint32_t& info) {
    const gx2::SurfaceInfo li = gx2::surface_info(s, level);
    base = view_address(s, level) >> 8;
    size = ((li.pitch / 8 - 1) & 0x3FF) | (((li.pitch * li.height / 64 - 1) & 0xFFFFF) << 10);
    uint32_t number = 0;
    switch (gx2::surface_format::type(s.format)) {
    case gx2::surface_format::kTypeSnorm: number = 1; break;
    case gx2::surface_format::kTypeUint: number = 4; break;
    case gx2::surface_format::kTypeSint: number = 5; break;
    case gx2::surface_format::kTypeSrgb: number = 6; break;
    case gx2::surface_format::kTypeFloat: number = 7; break;
    default: break;
    }
    info = ((s.format & 0x3F) << 2) | ((li.tile_mode & 0xF) << 8) | (number << 12);
}

uint32_t db_format_of(uint32_t format) {
    switch (format) {
    case gx2::surface_format::kUnormR16: return 1;
    case gx2::surface_format::kFloatR32: return 6;
    case gx2::surface_format::kFloatD24S8: return 5;
    case gx2::surface_format::kFloatX8X24: return 7;
    default: return 3; // DEPTH_8_24
    }
}

} // namespace

void DkRenderer::copy_target_to(Target* from, Target* to, uint32_t width, uint32_t height, const char* what) {
    width = std::min({width, from->pitch, to->pitch});
    height = std::min({height, from->height, to->height});
    if (width == 0 || height == 0 || from == to) return;
    DkCmdBuf c = cmd();
    flush_pending_copy(c, from);
    flush_pending_copy(c, to);
    nx_barrier(c, DkBarrier_Fragments, 0); // its rendering, and earlier reads of the destination, done
    DkImageView sv, dv;
    dkImageViewDefaults(&sv, &from->image);
    dkImageViewDefaults(&dv, &to->image);
    const DkImageRect srect = {0, 0, 0, std::min(scaled_dim(width, from->scale), from->img_w),
                               std::min(scaled_dim(height, from->scale), from->img_h), 1};
    const DkImageRect drect = {0, 0, 0, std::min(scaled_dim(width, to->scale), to->img_w),
                               std::min(scaled_dim(height, to->scale), to->img_h), 1};
    const bool same = from->f.bytes == to->f.bytes && srect.width == drect.width && srect.height == drect.height;
    if (same) dkCmdBufCopyImage(c, &sv, &srect, &dv, &drect, 0);
    else dkCmdBufBlitImage(c, &sv, &srect, &dv, &drect, DkBlitFlag_FilterLinear, 0);
    note_target_read(from);
    mark_copy(from);
    mark_copy(to);
    if (!lazy_barrier_) uploads_pending_ = true; // (full barrier and image invalidation before the next draw)
    to->written = ++stamp_;
    to->written_frame = frame_number_;
    if (!to->depth) note_written(to);
    if (surface_copies_reported_ < 40) {
        ++surface_copies_reported_;
        std::fprintf(stderr,
                     "ttt2: deko3d: %s (F2.5m) 0x%08X %ux%u fmt 0x%03X tile %u %s -> 0x%08X %ux%u fmt 0x%03X tile %u, "
                     "%ux%u by the %s engine (frame %llu)\n",
                     what, from->address, from->pitch, from->height, from->format, from->tile_mode,
                     from->depth ? "depth" : "colour", to->address, to->pitch, to->height, to->format, to->tile_mode,
                     width, height, same ? "copy" : "2D", static_cast<unsigned long long>(frame_number_));
    }
}

// F2.5m: GX2CopySurface, as gpu/vulkan/targets.cpp: between render targets on the GPU; a source only in guest memory
// is copied there by the CPU (retiling) and the destination marked as written by the CPU.
void DkRenderer::copy_surface(const gx2::Surface& src, uint32_t src_level, uint32_t src_slice, const gx2::Surface& dst,
                              uint32_t dst_level, uint32_t dst_slice) {
    const host::nx::RcScope rc_scope_(host::nx::kRcCopySurface); // S2-V
    ++copies_;
    ++surface_copies_;
    uint32_t sb, ss, si, db, ds, di;
    surface_level_registers(src, src_level, sb, ss, si);
    surface_level_registers(dst, dst_level, db, ds, di);
    const bool src_depth = (src.use & gx2::surface_use::kDepthBuffer) != 0;
    Target* from = const_cast<Target*>(newest_target(strip_swizzle(sb << 8, (si >> 8) & 0xF), src_depth));
    if (from == nullptr) {
        uint32_t address = 0, bytes = 0;
        const bool ok = copy_surface_memory(src, src_level, src_slice, dst, dst_level, dst_slice, address, bytes);
        if (surface_copies_reported_ < 40) {
            ++surface_copies_reported_;
            std::fprintf(stderr,
                         "ttt2: deko3d: copy surface (F2.5m) in memory 0x%08X %ux%u fmt 0x%03X tile %u lvl %u slice %u -> "
                         "0x%08X %ux%u fmt 0x%03X tile %u lvl %u slice %u: %s (frame %llu)\n",
                         uint32_t{src.image}, uint32_t{src.width}, uint32_t{src.height}, uint32_t{src.format},
                         uint32_t{src.tile_mode}, src_level, src_slice, uint32_t{dst.image}, uint32_t{dst.width},
                         uint32_t{dst.height}, uint32_t{dst.format}, uint32_t{dst.tile_mode}, dst_level, dst_slice,
                         ok ? "copied" : "NOT SUPPORTED", static_cast<unsigned long long>(frame_number_));
        }
        if (!ok) {
            ++surface_copies_failed_;
            return;
        }
        ++surface_copies_memory_;
        cpu_wrote(address, bytes);
        return;
    }
    if (src_slice != 0 || dst_slice != 0) {
        ++surface_copies_failed_;
        report_once("GX2CopySurface between render target slices (skipped), source slice", src_slice);
        return;
    }
    Target* to = src_depth ? depth_target(db, ds, db_format_of(dst.format) | (((di >> 8) & 0xF) << 15))
                           : color_target(db, ds, di);
    if (to == nullptr) {
        ++surface_copies_failed_;
        return;
    }
    copy_target_to(from, to, std::max(1u, uint32_t{src.width} >> src_level), std::max(1u, uint32_t{src.height} >> src_level),
                   "copy surface");
}

// F2.5m: GX2ResolveAAColorBuffer. Render targets are single-sampled here: a resolve is a copy.
void DkRenderer::resolve_color(const gx2::ColorBuffer& src, const gx2::Surface& dst, uint32_t dst_level,
                               uint32_t dst_slice) {
    const host::nx::RcScope rc_scope_(host::nx::kRcResolve); // S2-V
    ++copies_;
    ++resolves_;
    Target* from = color_target(src);
    if (from == nullptr) return;
    uint32_t db, ds, di;
    surface_level_registers(dst, dst_level, db, ds, di);
    if (dst_slice != 0) report_once("resolve to a slice other than 0, slice", dst_slice);
    Target* to = color_target(db, ds, di);
    if (to == nullptr) return;
    copy_target_to(from, to, src.surface.width, src.surface.height, "resolve");
}

// ----------------------------------------------------------------- clears

void DkRenderer::clear_color(const Registers&, const gx2::ColorBuffer& buffer, const float rgba[4]) {
    const host::nx::RcScope rc_scope_(host::nx::kRcClear); // S2-V
    ++clears_;
    Target* t = color_target(buffer);
    if (t == nullptr) return;
    // P8a/P8c/S3-M: keep skipped shadow blur (0xF439E000 1024x1024 or 512x512 MEM1) white (1,1,1,1) and skipped bloom
    // (864x480) black (0,0,0,0), avoiding guest black clears that darken the floor or drop targets to CPU.
    if (shadow_mode_ == 2 && is_mem1_shadow_dim(t)) {
        if (t->shadow_clear_gen != shadow_clear_gen_ || t->written <= t->overwritten) {
            clear_new_color_target(*t, 1.0f, 1.0f, 1.0f, 1.0f);
            t->shadow_clear_gen = shadow_clear_gen_;
        }
        t->written = ++stamp_;
        t->written_frame = frame_number_;
        t->used_frame = frame_number_;
        note_written(t);
        return;
    }
    // G184/G184d: Half-Rate on odd frames skips the shadow blur clear ONLY when this exact target was
    // already rendered on a previous frame (never on first frame / 1024<->512 switch).
    if (is_mem1_shadow_dim(t) && t == shadow_blur_target_ && can_skip_half_shadow(t->pitch)) {
        if (t->written <= t->overwritten) NX_STAT(++shadow_half_overwritten_);
        t->written = ++stamp_;
        t->written_frame = frame_number_;
        t->used_frame = frame_number_;
        return;
    }
    if (!bloom_enabled_ && t->pitch == 864 && t->height == 480) {
        if (!bloom_cleared_ || t->written <= t->overwritten) {
            clear_new_color_target(*t, 0.0f, 0.0f, 0.0f, 0.0f);
            bloom_cleared_ = true;
        }
        t->written = ++stamp_;
        t->written_frame = frame_number_;
        t->used_frame = frame_number_;
        note_written(t);
        return;
    }
    DkCmdBuf c = cmd();
    flush_pending_copy(c, t);
    DkImageView view;
    dkImageViewDefaults(&view, &t->image);
    const DkImageView* colors = &view;
    dkCmdBufBindRenderTargets(c, &colors, 1, nullptr);
    DkScissor all = {0, 0, t->img_w, t->img_h};
    dkCmdBufSetScissors(c, 0, &all, 1);
    state_.rt_valid = false;
    state_.has_sc = false;
    const uint32_t type = (t->format >> 8) & 0xF;
    if (t->integer) {
        uint32_t value[4];
        for (int i = 0; i < 4; ++i) {
            value[i] = type == gx2::surface_format::kTypeUint ? static_cast<uint32_t>(rgba[i])
                                                               : static_cast<uint32_t>(static_cast<int32_t>(rgba[i]));
        }
        dkCmdBufClearColor(c, 0, DkColorMask_RGBA, value);
    } else {
        dkCmdBufClearColor(c, 0, DkColorMask_RGBA, rgba);
    }
    t->written = ++stamp_;
    t->written_frame = frame_number_;
    note_written(t);
}

void DkRenderer::clear_depth_stencil(const Registers&, const gx2::DepthBuffer& buffer, uint32_t flags, float depth,
                                     uint32_t stencil) {
    const host::nx::RcScope rc_scope_(host::nx::kRcClear); // S2-V
    ++clears_;
    Target* t = depth_target(buffer);
    if (t == nullptr) return;
    if (shadow_mode_ == 2 && is_mem1_shadow_dim(t)) {
        if (t->shadow_clear_gen != shadow_clear_gen_ || t->written <= t->overwritten) {
            clear_new_depth_target(*t, 1.0f);
            t->shadow_clear_gen = shadow_clear_gen_;
        }
        t->written = ++stamp_;
        t->written_frame = frame_number_;
        t->used_frame = frame_number_;
        return;
    }
    // G184/G184d: Half-Rate odd frame skips shadow depth clear only when the matching blur is ready.
    // Do NOT bump t->written on 0xF4A1F000 depth (it aliases the 1280x720 scene depth buffer).
    if (is_mem1_shadow_dim(t) && can_skip_half_shadow(t->pitch)) {
        t->used_frame = frame_number_;
        return;
    }
    const bool clear_depth = (flags & 1) != 0;                    // GX2_CLEAR_FLAGS_DEPTH
    const bool clear_stencil = (flags & 2) != 0 && t->f.stencil;  // GX2_CLEAR_FLAGS_STENCIL
    if (!clear_depth && !clear_stencil) return;
    DkCmdBuf c = cmd();
    flush_pending_copy(c, t);
    DkImageView view;
    dkImageViewDefaults(&view, &t->image);
    dkCmdBufBindRenderTargets(c, nullptr, 0, &view);
    DkScissor all = {0, 0, t->img_w, t->img_h};
    dkCmdBufSetScissors(c, 0, &all, 1);
    state_.rt_valid = false;
    state_.has_sc = false;
    dkCmdBufClearDepthStencil(c, clear_depth, std::clamp(depth, 0.0f, 1.0f), clear_stencil ? 0xFF : 0,
                              static_cast<uint8_t>(stencil));
    t->written = ++stamp_;
    t->written_frame = frame_number_;
}

// ----------------------------------------------------------------- shaders

void DkRenderer::load_dkc() {
    // G157: [dev] TTT2_NX_DKC=<file name> loads another shader cache from the same folder (an A/B of shaders.dkc
    // builds, e.g. glsl_fastload.py --bool01 --sel, with the same nro). Only a plain file name is taken.
    static std::string dkc_path = kDkcPath;
    if (const char* v = std::getenv("TTT2_NX_DKC"); v && *v && !std::strchr(v, '/') && !std::strchr(v, ':')) {
        dkc_path = std::string("sdmc:/switch/ttt2-nx/") + v;
    }
    const char* const kDkcPath = dkc_path.c_str();
    std::fprintf(stderr, "ttt2: deko3d: shader cache %s (G157, TTT2_NX_DKC)\n", kDkcPath);
    FILE* f = std::fopen(kDkcPath, "rb");
    // G204: an empty cache when there is none or it is not one: every shader is then compiled here (slow, but drawn).
    const auto empty_cache = [this] {
        dkc_.assign(16, 0);
        std::memcpy(dkc_.data(), "TTT2DKC1", 8);
        dkc_index_.clear();
        mkdir(kMissingDir, 0777);
        load_local_shaders();
    };
    if (f == nullptr) {
        std::fprintf(stderr, "ttt2: deko3d: no %s: every shader is compiled on the console (G204); the PC builder makes it\n", kDkcPath);
        empty_cache();
        return;
    }
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    // G204: room for the shaders compiled here (and those of shaders-local/), so adding one seldom moves the cache.
    dkc_.reserve((size > 0 ? static_cast<size_t>(size) : 0) + (8u << 20));
    dkc_.resize(size > 0 ? static_cast<size_t>(size) : 0);
    const size_t got = dkc_.empty() ? 0 : std::fread(dkc_.data(), 1, dkc_.size(), f);
    std::fclose(f);
    uint32_t count = 0;
    if (got < 16 || std::memcmp(dkc_.data(), "TTT2DKC1", 8) != 0) {
        std::fprintf(stderr, "ttt2: deko3d: %s is not a shader cache\n", kDkcPath);
        empty_cache();
        return;
    }
    std::memcpy(&count, dkc_.data() + 8, 4);
    if (16 + uint64_t{count} * sizeof(deko_abi::DkcEntry) > got) count = 0;
    dkc_index_.resize(count);
    std::memcpy(dkc_index_.data(), dkc_.data() + 16, count * sizeof(deko_abi::DkcEntry));
    mkdir(kMissingDir, 0777);
    std::fprintf(stderr, "ttt2: deko3d: %u compiled shaders in %s (%zu KiB)\n", count, kDkcPath, dkc_.size() >> 10);
    load_local_shaders();
}

std::optional<deko_abi::DkcEntry> DkRenderer::add_dkc(uint64_t key, const uint8_t* dksh, size_t size) {
    DkshHeader h;
    if (size < sizeof h) return std::nullopt;
    std::memcpy(&h, dksh, sizeof h);
    if (std::memcmp(dksh, "DKSH", 4) != 0 || h.num_programs < 1 || uint64_t{h.control_sz} + h.code_sz > size ||
        h.programs_off + 32 > h.control_sz) {
        return std::nullopt;
    }
    const size_t at = (dkc_.size() + 255) & ~size_t{255}; // aligned as the control section is read in place
    if (at + size > UINT32_MAX) return std::nullopt;
    dkc_.resize(at + size);
    std::memcpy(dkc_.data() + at, dksh, size);
    const deko_abi::DkcEntry e{key, static_cast<uint32_t>(at), static_cast<uint32_t>(size)};
    const auto pos = std::lower_bound(dkc_index_.begin(), dkc_index_.end(), key,
                                      [](const deko_abi::DkcEntry& d, uint64_t k) { return d.key < k; });
    if (pos != dkc_index_.end() && pos->key == key) *pos = e;
    else dkc_index_.insert(pos, e);
    return e;
}

void DkRenderer::load_local_shaders() {
    mkdir(kLocalShaderDir, 0777);
    if (DIR* dir = opendir(kLocalShaderDir)) {
        uint32_t loaded = 0, kept_out = 0;
        size_t bytes = 0;
        while (const dirent* d = readdir(dir)) {
            // <vs|ps>_<16 hex digits>.dksh (the .tmp of a write cut short is not taken)
            const char* name = d->d_name;
            const size_t n = std::strlen(name);
            if (n != 3 + 16 + 5 || std::strcmp(name + 19, ".dksh") != 0 || name[2] != '_') continue;
            char hex[17];
            std::memcpy(hex, name + 3, 16);
            hex[16] = 0;
            char* end = nullptr;
            const uint64_t key = std::strtoull(hex, &end, 16);
            if (end != hex + 16) continue;
            const auto at = std::lower_bound(dkc_index_.begin(), dkc_index_.end(), key,
                                             [](const deko_abi::DkcEntry& e, uint64_t k) { return e.key < k; });
            if (at != dkc_index_.end() && at->key == key) continue; // shaders.dkc has it now (a newer builder run)
            std::string path = std::string(kLocalShaderDir) + "/" + name;
            std::vector<uint8_t> data;
            if (FILE* f = std::fopen(path.c_str(), "rb")) {
                std::fseek(f, 0, SEEK_END);
                const long size = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                if (size > 0 && size < (4l << 20)) {
                    data.resize(static_cast<size_t>(size));
                    if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
                }
                std::fclose(f);
            }
            if (!data.empty() && add_dkc(key, data.data(), data.size())) {
                ++loaded;
                bytes += data.size();
            } else {
                ++kept_out;
            }
        }
        closedir(dir);
        local_loaded_ = loaded;
        std::fprintf(stderr, "ttt2: deko3d: G204: %u shaders compiled on this console before, from %s (%zu KiB)%s\n", loaded,
                     kLocalShaderDir, bytes >> 10, kept_out ? " (some files not valid, left out)" : "");
    }
    cafe::gpu::deko_compiler::start();
}

std::optional<deko_abi::DkcEntry> DkRenderer::compile_missing(latte::Stage stage, const char* kind, uint64_t glsl,
                                                             const std::string& text) {
    std::vector<uint8_t> dksh;
    std::string log;
    double ms = 0;
    const bool ok = cafe::gpu::deko_compiler::compile(stage == latte::Stage::kVertex, text, dksh, log, ms);
    std::optional<deko_abi::DkcEntry> e;
    if (ok) e = add_dkc(glsl, dksh.data(), dksh.size());
    if (!e) {
        ++compile_failed_;
        for (char& c : log) c = c == '\n' ? ' ' : c;
        if (log.size() > 400) log.resize(400);
        std::fprintf(stderr, "ttt2: deko3d: G204: %s %016llx not in shaders.dkc and not compiled here (%.0f ms): %s\n", kind,
                     static_cast<unsigned long long>(glsl), ms, ok ? "uam gave a DKSH that is not valid" : log.c_str());
        return std::nullopt;
    }
    ++compiled_here_;
    compile_ms_ += ms;
    compile_max_ms_ = std::max(compile_max_ms_, ms);
    std::fprintf(stderr, "ttt2: deko3d: G204: %s %016llx not in shaders.dkc: compiled here in %.0f ms (%zu B GLSL, %zu B DKSH), "
                         "kept in shaders-local/\n", kind, static_cast<unsigned long long>(glsl), ms, text.size(), dksh.size());
    keep_local(kind, glsl, std::move(dksh));
    return e;
}

// G207: the background jobs that finished: into dkc_ (their draws are drawn from the next lookup) and shaders-local/.
void DkRenderer::collect_compiled() {
    std::vector<cafe::gpu::deko_compiler::Done> done;
    cafe::gpu::deko_compiler::take_done(done);
    for (auto& d : done) {
        compile_inflight_.erase(d.key);
        const char* kind = d.vertex ? "vs" : "ps";
        std::optional<deko_abi::DkcEntry> e;
        if (d.ok) e = add_dkc(d.key, d.dksh.data(), d.dksh.size());
        if (!e) {
            compile_bad_.insert(d.key);
            ++compile_failed_;
            for (char& c : d.log) c = c == '\n' ? ' ' : c;
            if (d.log.size() > 400) d.log.resize(400);
            std::fprintf(stderr, "ttt2: deko3d: G204: %s %016llx not in shaders.dkc and not compiled here (%.0f ms, background): %s\n",
                         kind, static_cast<unsigned long long>(d.key), d.ms,
                         d.ok ? "uam gave a DKSH that is not valid" : d.log.c_str());
            continue;
        }
        ++compiled_here_;
        compile_ms_ += d.ms;
        compile_max_ms_ = std::max(compile_max_ms_, d.ms);
        std::fprintf(stderr, "ttt2: deko3d: G207: %s %016llx not in shaders.dkc: compiled here in the background in %.0f ms "
                             "(%zu B GLSL, %zu B DKSH), kept in shaders-local/; %zu still queued\n",
                     kind, static_cast<unsigned long long>(d.key), d.ms, d.glsl_bytes, d.dksh.size(), compile_inflight_.size());
        keep_local(kind, d.key, std::move(d.dksh));
    }
}

void DkRenderer::keep_local(const char* kind, uint64_t glsl, std::vector<uint8_t>&& dksh) {
    // On the SD writer; a .tmp renamed when whole, so a write cut short is never loaded.
    char path[160];
    std::snprintf(path, sizeof path, "%s/%s_%016llx.dksh", kLocalShaderDir, kind, static_cast<unsigned long long>(glsl));
    auto job = std::make_shared<std::pair<std::string, std::vector<uint8_t>>>(path, std::move(dksh));
    sd_writer().start();
    sd_writer().post([job] {
        const std::string tmp = job->first + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) return;
        const bool whole = std::fwrite(job->second.data(), 1, job->second.size(), f) == job->second.size();
        const bool closed = std::fclose(f) == 0;
        if (whole && closed) {
            std::remove(job->first.c_str());
            std::rename(tmp.c_str(), job->first.c_str());
        } else {
            std::remove(tmp.c_str());
        }
    });
}

const latte::Program* DkRenderer::program(uint32_t address, uint32_t size, uint64_t& hash) {
    const uint64_t key = (uint64_t{address} << 32) | size;
    auto it = programs_.find(key);
    const auto decode = [&](ProgramEntry& e) {
        e = ProgramEntry{0, {}, false};
        if (size != 0 && guest_memory_committed(address, size)) {
            std::vector<uint32_t> words(size / 4);
            std::memcpy(words.data(), guest_pointer(address), words.size() * 4); // little-endian, the GPU's order
            e.hash = fnv(words.data(), words.size() * 4);
            std::string error;
            e.ok = latte::decode(words, e.program, error);
            if (!e.ok) std::fprintf(stderr, "ttt2: deko3d: shader at 0x%08X: %s\n", address, error.c_str());
        }
    };
    if (it == programs_.end()) {
        ProgramEntry e{0, {}, false};
        decode(e);
        it = programs_.emplace(key, std::move(e)).first;
        if (size != 0) {
            for_pages(address, uint64_t{address} + size, [&](uint32_t page) {
                std::vector<uint64_t>& keys = program_pages_[page];
                if (std::find(keys.begin(), keys.end(), key) == keys.end()) keys.push_back(key);
            });
        }
    } else if (__builtin_expect(it->second.dirty, 0)) {
        // G197: written over since the decode: the same bytes keep it, others are decoded again.
        ProgramEntry& e = it->second;
        e.dirty = false;
        const uint32_t n = size & ~3u;
        if (n != 0 && guest_memory_committed(address, n) && fnv(guest_pointer(address), n) == e.hash) {
            ++programs_rehashed_same_;
        } else {
            const uint64_t old = e.hash;
            decode(e);
            ++programs_redecoded_;
            if (programs_redecoded_ <= 32) {
                std::fprintf(stderr, "ttt2: deko3d: G197: program at 0x%08X (%u B) changed: %016llx -> %016llx\n", address,
                             size, static_cast<unsigned long long>(old), static_cast<unsigned long long>(e.hash));
            }
        }
    }
    hash = it->second.hash;
    return it->second.ok ? &it->second.program : nullptr;
}

void DkRenderer::mark_programs_dirty(uint32_t address, uint64_t end) {
    if (programs_.empty()) return;
    if (end - address > (64u << 20)) { // huge: every program in range
        for (auto& [k, e] : programs_) {
            const uint32_t a = static_cast<uint32_t>(k >> 32), n = static_cast<uint32_t>(k);
            if (a < end && uint64_t{a} + n > address) e.dirty = true;
        }
        return;
    }
    for_pages(address, end, [&](uint32_t page) {
        const auto it = program_pages_.find(page);
        if (it == program_pages_.end()) return;
        for (uint64_t k : it->second) {
            const uint32_t a = static_cast<uint32_t>(k >> 32), n = static_cast<uint32_t>(k);
            if (a < end && uint64_t{a} + n > address) {
                if (auto p = programs_.find(k); p != programs_.end()) p->second.dirty = true;
            }
        }
    });
}

const Shader* DkRenderer::shader(latte::Stage stage, uint32_t address, uint32_t size, uint32_t fetch_address,
                                 uint32_t fetch_size, const latte::ShaderEnvironment& env) {
    uint64_t program_hash = 0, fetch_hash = 0;
    const latte::Program* p = program(address, size, program_hash);
    if (p == nullptr) return nullptr;
    const latte::Program* fetch = nullptr;
    if (stage == latte::Stage::kVertex && fetch_address != 0) fetch = program(fetch_address, fetch_size, fetch_hash);
    const uint64_t keys[3] = {program_hash, fetch_hash, latte::environment_key(env)};
    const uint64_t key = fnv(keys, sizeof(keys));
    ShaderFast& sf = shader_fast_[(key ^ (key >> 16)) & 255u];
    if (__builtin_expect(sf.valid && sf.key == key, 1)) return sf.sh;
    if (auto it = shaders_.find(key); it != shaders_.end()) {
        sf = {key, it->second, true};
        return it->second;
    }
    // G207: compiling in the background: the draw is skipped until it is done (then the lookup below finds it).
    if (!compile_pending_.empty()) {
        if (auto it = compile_pending_.find(key); it != compile_pending_.end()) {
            if (compile_inflight_.count(it->second)) collect_compiled();
            if (compile_inflight_.count(it->second)) {
                ++compile_skipped_draws_;
                return nullptr;
            }
            compile_pending_.erase(it);
        }
    }
    // S2-S: the same programs with another environment in the slots they do not sample: no translation.
    const uint64_t pair = fnv(keys, 2 * sizeof(uint64_t));
    // (G172: in latte/, shared with cafe-shader build; env.stage == stage, build_environment sets it.)
    const auto masked_key = [&](uint32_t mask) { return latte::masked_environment_key(pair, env, mask); };
    const Shader* cached = nullptr;
    uint32_t known_mask = 0;
    bool have_mask = false;
    uint64_t mkey = 0;
    if (auto m = shader_tex_masks_.find(pair); m != shader_tex_masks_.end()) {
        have_mask = true;
        known_mask = m->second;
        mkey = masked_key(known_mask);
        if (auto it = shaders_masked_.find(mkey); it != shaders_masked_.end()) {
            cached = it->second;
            if (!shader_check_) {
                ++masked_hits_;
                shaders_[key] = cached;
                sf = {key, cached, true};
                return cached;
            }
        }
    }
    // S2-T: a translation kept on the SD from an earlier session.
    const PersistEntry* pe = nullptr;
    if (have_mask && persist_on_) {
        if (auto it = persist_.find(mkey); it != persist_.end()) pe = &it->second;
    }
    if (pe != nullptr && !shader_check_) {
        if (const Shader* hit = shader_from_persist(*pe)) {
            ++persist_hits_;
            if (rec_mode_ >= 2) {
                record_shader(env, mkey, pe->texture_mask, address, size, program_hash, fetch_address, fetch_size, fetch_hash,
                              fetch != nullptr);
            }
            shaders_masked_.emplace(mkey, hit);
            shaders_[key] = hit;
            sf = {key, hit, true};
            return hit;
        }
        ++persist_fallbacks_;
    }
    translate_reused_ = false;
    const Shader* s = shader_translate(stage, p, fetch, program_hash, env, key);
    if (s == nullptr) {
        if (last_translated_) { // B1: missing from shaders.dkc (or no room): kept for the PC
            record_shader(env, masked_key(last_texture_mask_), last_texture_mask_, address, size, program_hash,
                          fetch_address, fetch_size, fetch_hash, fetch != nullptr);
        }
        return nullptr;
    }
    if (pe != nullptr && shader_check_) {
        const latte::TranslatedShader& i = s->info;
        const bool same = pe->glsl == s->key && pe->texture_mask == i.texture_mask && pe->shadow_mask == i.shadow_mask &&
                          (pe->uses_registers != 0) == i.uses_registers && pe->constant_bank_mask == i.constant_bank_mask &&
                          std::memcmp(pe->constant_bank_extent, i.constant_bank_extent, sizeof i.constant_bank_extent) == 0 &&
                          pe->buffer_mask == i.buffer_mask && std::memcmp(pe->vb_extent, i.vb_extent, sizeof i.vb_extent) == 0 &&
                          pe->stream_out_complete == i.stream_out_complete && (pe->ubo != 0) == (s->ubo_banks != 0);
        ++persist_checked_;
        if (!same) {
            ++persist_bad_;
            report_once("S2-T: SHADERCHECK: the SD's translation differs", static_cast<uint32_t>(mkey));
        }
    }
    if (shader_check_) {
        auto [fe, fresh] = first_env_.try_emplace(pair, env);
        if (!fresh && translate_reused_) {
            ++reused_;
            const latte::ShaderEnvironment& a = fe->second;
            const uint32_t tm = s->info.texture_mask;
            bool sampled = false, unsampled = false;
            for (uint32_t i = 0; i < 18; ++i) {
                const bool d = a.textures[i].dim != env.textures[i].dim || a.textures[i].kind != env.textures[i].kind;
                (tm & (1u << i) ? sampled : unsampled) |= d;
            }
            bool psin = a.ps_input_count != env.ps_input_count;
            for (int i = 0; i < 32 && !psin; ++i) {
                const auto &x = a.ps_inputs[i], &y = env.ps_inputs[i];
                psin = x.semantic != y.semantic || x.default_value != y.default_value || x.flat != y.flat || x.linear != y.linear ||
                       x.centroid != y.centroid || x.point_sprite != y.point_sprite;
            }
            const bool d[16] = {
                a.uniform_registers != env.uniform_registers, sampled, unsampled,
                std::memcmp(a.vs_out_semantic, env.vs_out_semantic, 32) != 0, psin,
                std::memcmp(a.vtx_semantic, env.vtx_semantic, 32) != 0,
                a.clip_space_dx != env.clip_space_dx || a.point_size_export != env.point_size_export,
                a.stream_out_mask != env.stream_out_mask || std::memcmp(a.stream_out_stride, env.stream_out_stride, 8) != 0,
                a.ps_position_input != env.ps_position_input || a.ps_param_gen_gpr != env.ps_param_gen_gpr,
                a.ps_front_face != env.ps_front_face || a.ps_front_face_gpr != env.ps_front_face_gpr,
                a.cb_shader_mask != env.cb_shader_mask, std::memcmp(a.color_kind, env.color_kind, 8) != 0,
                a.multiwrite != env.multiwrite, a.alpha_func != env.alpha_func, a.fighter_look != env.fighter_look,
                std::memcmp(a.point_sprite_override, env.point_sprite_override, 4) != 0 || a.point_sprite_top_1 != env.point_sprite_top_1};
            for (int i = 0; i < 16; ++i) env_diff_[i] += d[i];
        }
    }
    const uint32_t mask = s->info.texture_mask;
    if (have_mask && mask != known_mask) {
        ++masked_bad_;
        report_once("S2-S: texture_mask differs between environments", static_cast<uint32_t>(pair));
        return s;
    }
    if (cached != nullptr) {
        ++masked_checked_;
        if (cached != s) {
            ++masked_bad_;
            report_once("S2-S: SHADERCHECK MISMATCH", static_cast<uint32_t>(mkey));
        }
    }
    if (!have_mask) {
        shader_tex_masks_.emplace(pair, mask);
        mkey = masked_key(mask);
    }
    shaders_masked_.emplace(mkey, s);
    if (last_translated_) {
        record_shader(env, mkey, mask, address, size, program_hash, fetch_address, fetch_size, fetch_hash, fetch != nullptr);
    }
    if (persist_on_ && persist_.find(mkey) == persist_.end()) { // S2-T: kept for the next sessions
        const PersistEntry e = latte::cache::persist_entry(mkey, pair, s->key, s->info, s->ubo_banks != 0);
        persist_.emplace(mkey, e);
        persist_pending_.push_back(e);
    }
    return s;
}

const Shader* DkRenderer::shader_translate(latte::Stage stage, const latte::Program* p, const latte::Program* fetch,
                                           uint64_t program_hash, const latte::ShaderEnvironment& env, uint64_t key) {
    const Shader*& entry = shaders_[key]; // stays null if the shader fails
    const char* kind = stage == latte::Stage::kVertex ? "vs" : "ps";
    // S2-R: the time this takes (translation, lookup, load) and the code it loads, for the trace and the longest frame.
    struct ShaderTimer {
        DkRenderer& r;
        uint32_t code = 0;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~ShaderTimer() {
            r.ff_shader_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++r.ff_shaders_;
            host::nx::ft(host::nx::kFtShaderEnd, code);
        }
    };
    host::nx::ft(host::nx::kFtShaderBegin, stage == latte::Stage::kVertex ? 0u : 1u);
    ShaderTimer shader_timer{*this};
    const host::nx::RcScope rc_scope_(host::nx::kRcShader); // S2-V
    latte::TranslatedShader info;
    std::string error;
    bool ubo = kc_ubo_;
    last_translated_ = false;
    if (!latte::translate(*p, fetch, env, info, error, ubo ? latte::Dialect::kDekoUbo : latte::Dialect::kDeko)) {
        std::fprintf(stderr, "ttt2: deko3d: cannot translate %s %016llx: %s\n", kind,
                     static_cast<unsigned long long>(program_hash), error.c_str());
        return nullptr;
    }
    last_translated_ = true; // B1
    last_texture_mask_ = info.texture_mask;
    if ((info.constant_bank_mask & ((1u << deko_abi::kConstantBankUbos) - 1)) == 0) ubo = false; // (same text)
    uint64_t glsl = deko_abi::glsl_key(info.glsl.data(), info.glsl.size());
    const auto lookup = [this](uint64_t k) {
        const auto at = std::lower_bound(dkc_index_.begin(), dkc_index_.end(), k,
                                         [](const deko_abi::DkcEntry& e, uint64_t key) { return e.key < key; });
        return at != dkc_index_.end() && at->key == k ? at : dkc_index_.end();
    };
    if (auto it = modules_.find(glsl); it != modules_.end()) {
        translate_reused_ = true; // S2-S diagnostic
        return entry = it->second.get();
    }
    auto found = lookup(glsl);
    if (found == dkc_index_.end() && ubo) {
        // F2.5b: no uniform-buffer variant compiled; the storage-buffer one (an older harvest's) does the same.
        latte::TranslatedShader alt;
        if (latte::translate(*p, fetch, env, alt, error, latte::Dialect::kDeko)) {
            const uint64_t k = deko_abi::glsl_key(alt.glsl.data(), alt.glsl.size());
            const auto it = modules_.find(k);
            const auto at = it != modules_.end() ? dkc_index_.end() : lookup(k);
            if (it != modules_.end() || at != dkc_index_.end()) {
                ++ubo_fallbacks_;
                // The uniform-buffer variant is saved for the next harvest all the same.
                save_missing(kind, glsl, info.glsl);
                if (it != modules_.end()) {
                    translate_reused_ = true; // S2-S diagnostic
                    return entry = it->second.get();
                }
                info = std::move(alt);
                glsl = k;
                found = at;
                ubo = false;
            }
        }
    }
    if (found == dkc_index_.end()) {
        // Not harvested yet: kept for the next shaders.dkc (copy logs/missing-shaders/ to the PC).
        ++missing_shaders_;
        save_missing(kind, glsl, info.glsl);
        if (cafe::gpu::deko_compiler::background()) {
            // G207: queued for the compiler thread; its draws are skipped meanwhile and the game goes on. Not cached
            // as a failure (`entry` dropped from shaders_), so shader() asks again once it is done. A GLSL uam
            // rejected (compile_bad_) is cached as a failure, as before.
            if (!compile_bad_.count(glsl)) {
                if (!compile_inflight_.count(glsl) &&
                    cafe::gpu::deko_compiler::submit(glsl, stage == latte::Stage::kVertex, info.glsl)) {
                    compile_inflight_.insert(glsl);
                }
                if (compile_inflight_.count(glsl)) {
                    compile_pending_[key] = glsl;
                    shaders_.erase(key); // (`entry` refers to it: not used after this)
                    ++compile_skipped_draws_;
                    return nullptr;
                }
            }
        } else if (const auto e = compile_missing(stage, kind, glsl, info.glsl)) {
            // G204: compiled here, the draw waiting for it (a pause the first time, never a missing piece).
            return entry = load_module(glsl, *e, std::move(info), ubo, shader_timer.code);
        }
        report_once("shader not in shaders.dkc, saved to logs/missing-shaders", static_cast<uint32_t>(glsl));
        return nullptr;
    }
    return entry = load_module(glsl, *found, std::move(info), ubo, shader_timer.code);
}

// A module of shaders.dkc into code memory (S2-T: out of shader_translate, for the translations kept on the SD too).
const Shader* DkRenderer::load_module(uint64_t glsl, const deko_abi::DkcEntry& found, latte::TranslatedShader&& info,
                                      bool ubo, uint32_t& code) {
    DkshHeader h;
    std::memcpy(&h, dkc_.data() + found.offset, sizeof h);
    uint32_t at = (code_used_ + DK_SHADER_CODE_ALIGNMENT - 1) & ~(DK_SHADER_CODE_ALIGNMENT - 1);
    if (at + h.code_sz + DK_SHADER_CODE_UNUSABLE_SIZE > kCodeMemory || h.control_sz + h.code_sz > found.size) {
        report_once("no room for shader code", static_cast<uint32_t>(glsl));
        return nullptr;
    }
    std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(code_)) + at, dkc_.data() + found.offset + h.control_sz, h.code_sz);
    code_used_ = at + h.code_sz;
    code_loaded_ = true;
    auto s = std::make_unique<Shader>();
    DkShaderMaker sm;
    dkShaderMakerDefaults(&sm, code_, at);
    sm.control = dkc_.data() + found.offset;
    dkShaderInitialize(&s->shader, &sm);
    s->info = std::move(info);
    std::string{}.swap(s->info.glsl); // S3-Y d: the text (15-70 KiB) is not read once the module is loaded
    s->dkc_offset = found.offset;
    s->dkc_size = found.size;
    s->key = glsl;
    s->code_size = h.code_sz;
    s->ubo_banks = ubo ? s->info.constant_bank_mask & ((1u << deko_abi::kConstantBankUbos) - 1) : 0;
    ubo_shaders_ += ubo;
    std::memcpy(&s->gprs, dkc_.data() + found.offset + h.programs_off + 8, 4); // DkshProgramHeader::num_gprs
    code = h.code_sz;
    const Shader* out = s.get();
    modules_.emplace(glsl, std::move(s));
    return out;
}

// S2-T: a shader from a translation kept on the SD: its module (loaded, or loaded now from shaders.dkc), no translation.
// Null when shaders.dkc does not have the module any more (then it is translated).
const Shader* DkRenderer::shader_from_persist(const PersistEntry& e) {
    if (auto it = modules_.find(e.glsl); it != modules_.end()) return it->second.get();
    const auto at = std::lower_bound(dkc_index_.begin(), dkc_index_.end(), e.glsl,
                                     [](const deko_abi::DkcEntry& d, uint64_t key) { return d.key < key; });
    if (at == dkc_index_.end() || at->key != e.glsl) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    host::nx::ft(host::nx::kFtShaderBegin, 2u); // (2: from the SD's translations)
    const host::nx::RcScope rc_scope_(host::nx::kRcShader); // S2-V
    latte::TranslatedShader info;
    info.texture_mask = e.texture_mask;
    info.shadow_mask = e.shadow_mask;
    info.uses_registers = e.uses_registers != 0;
    info.constant_bank_mask = e.constant_bank_mask;
    std::memcpy(info.constant_bank_extent, e.constant_bank_extent, sizeof info.constant_bank_extent);
    info.buffer_mask = e.buffer_mask;
    std::memcpy(info.vb_extent, e.vb_extent, sizeof info.vb_extent);
    info.stream_out_complete = e.stream_out_complete;
    uint32_t code = 0;
    const Shader* s = load_module(e.glsl, *at, std::move(info), e.ubo != 0, code);
    host::nx::ft(host::nx::kFtShaderEnd, code);
    ff_shader_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++ff_shaders_;
    persist_loads_ += s != nullptr;
    return s;
}

namespace {
constexpr const char* kPersistPath = "sdmc:/switch/ttt2-nx/shadercache.bin";
std::atomic<bool> g_persist_writing{false};
} // namespace

void DkRenderer::load_persist() {
    sd_writer().start(); // S3-X: at start-up, never during the game
    if (const char* v = std::getenv("TTT2_NX_SHADERCACHE"); v && std::strcmp(v, "0") == 0) persist_on_ = false;
    if (!persist_on_) {
        std::fprintf(stderr, "ttt2: deko3d: S2-T: shader translation cache off (TTT2_NX_SHADERCACHE=0)\n");
        return;
    }
    char tag[96];
    std::snprintf(tag, sizeof tag, "%s|v%u|%s", latte::translator_build_tag(), latte::cache::kPersistVersion,
                  kc_ubo_ ? "ubo" : "ssbo");
    persist_tag_ = latte::cache::persist_tag(latte::translator_build_tag(), kc_ubo_);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> data;
    if (FILE* f = std::fopen(kPersistPath, "rb")) {
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        data.resize(size > 0 ? static_cast<size_t>(size) : 0);
        if (!data.empty() && std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
        std::fclose(f);
    }
    uint64_t file_tag = 0;
    if (data.size() >= 16) std::memcpy(&file_tag, data.data() + 8, 8);
    const bool ok = data.size() >= 16 && std::memcmp(data.data(), "TTT2SC01", 8) == 0 && file_tag == persist_tag_;
    if (ok) {
        const size_t n = (data.size() - 16) / sizeof(PersistEntry);
        for (size_t i = 0; i < n; ++i) {
            PersistEntry e;
            std::memcpy(&e, data.data() + 16 + i * sizeof(PersistEntry), sizeof e);
            persist_.emplace(e.mkey, e);
            shader_tex_masks_.emplace(e.pair, e.texture_mask);
        }
        persist_read_ = n;
    } else {
        persist_fresh_ = true;
        if (FILE* f = std::fopen(kPersistPath, "wb")) {
            std::fwrite("TTT2SC01", 1, 8, f);
            std::fwrite(&persist_tag_, 1, 8, f);
            std::fclose(f);
        } else {
            persist_on_ = false;
        }
    }
    std::fprintf(stderr, "ttt2: deko3d: S2-T: shader translation cache: %zu kept (%s; %zu B read in %.1f ms), translator %s%s\n",
                 persist_read_, ok ? "same translator" : data.empty() ? "no file: started" : "another translator: started again",
                 data.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3, tag,
                 persist_on_ ? "" : " (cannot write it: off)");
}

// S2-T: appends the new translations, on a thread of its own (an SD write on the recording thread would be a stutter).
void DkRenderer::flush_persist() {
    if (!persist_on_ || persist_pending_.empty()) return;
    bool idle = false;
    if (!g_persist_writing.compare_exchange_strong(idle, true)) return;
    persist_written_ += persist_pending_.size();
    auto entries = std::make_shared<std::vector<PersistEntry>>(std::move(persist_pending_));
    persist_pending_.clear();
    sd_writer().post([entries] { // S3-X: the one SD writer, no new thread
        if (FILE* f = std::fopen(kPersistPath, "ab")) {
            std::fwrite(entries->data(), sizeof(PersistEntry), entries->size(), f);
            std::fclose(f);
        }
        g_persist_writing.store(false);
    });
}

// B1 (G172): the records of shaderrec/ (see rec_mode_).
void DkRenderer::init_records() {
    if (const char* v = std::getenv("TTT2_NX_SHADERREC")) rec_mode_ = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    if (rec_mode_ == 0) {
        std::fprintf(stderr, "ttt2: deko3d: B1: shader records off (TTT2_NX_SHADERREC=0)\n");
        return;
    }
    mkdir(kRecDir, 0777);
    latte::cache::RecordHeader want{};
    std::memcpy(want.magic, "TTT2RC01", 8);
    want.version = latte::cache::kRecordVersion;
    want.env_size = sizeof(latte::ShaderEnvironment);
    want.record_size = sizeof(latte::cache::DrawRecord);
    latte::cache::RecordHeader have{};
    long size = 0;
    if (FILE* f = std::fopen(kRecDraws, "rb")) {
        if (std::fread(&have, sizeof have, 1, f) != 1) have = {};
        std::fseek(f, 0, SEEK_END);
        size = std::ftell(f);
        std::fclose(f);
    }
    const bool same = std::memcmp(&have, &want, sizeof want) == 0;
    if (!same) {
        if (FILE* f = std::fopen(kRecDraws, "wb")) {
            std::fwrite(&want, sizeof want, 1, f);
            std::fclose(f);
        } else {
            rec_mode_ = 0;
        }
    }
    const long n = same ? (size - static_cast<long>(sizeof want)) / static_cast<long>(sizeof(latte::cache::DrawRecord)) : 0;
    std::fprintf(stderr, "ttt2: deko3d: B1: shader records (mode %u) in %s: %ld kept%s%s\n", rec_mode_, kRecDir, n,
                 same ? "" : " (new file)", rec_mode_ ? "" : " (cannot write: off)");
}

void DkRenderer::record_shader(const latte::ShaderEnvironment& env, uint64_t mkey, uint32_t texture_mask, uint32_t address,
                               uint32_t size, uint64_t hash, uint32_t fetch_address, uint32_t fetch_size, uint64_t fetch_hash,
                               bool has_fetch) {
    if (rec_mode_ == 0 || !rec_keys_.insert(mkey).second) return;
    // A program's bytes, once per session (the writer skips the files already on the SD). The hash is the one program()
    // took when it decoded them; if the memory changed since, nothing is kept.
    const auto add_program = [&](uint32_t a, uint32_t n, uint64_t h) {
        n &= ~3u;
        if (rec_programs_.count(h)) return true;
        if (n == 0 || !guest_memory_committed(a, n)) return false;
        RecProgram p{h, std::vector<uint8_t>(n)};
        std::memcpy(p.bytes.data(), guest_pointer(a), n);
        if (latte::cache::fnv1a(p.bytes.data(), n) != h) return false;
        rec_programs_.insert(h);
        rec_pending_programs_.push_back(std::move(p));
        return true;
    };
    if (!add_program(address, size, hash) || (has_fetch && !add_program(fetch_address, fetch_size, fetch_hash))) {
        ++rec_failed_;
        return;
    }
    latte::cache::DrawRecord r{};
    r.stage = static_cast<uint8_t>(env.stage);
    r.program_size = size & ~3u;
    r.fetch_size = has_fetch ? fetch_size & ~3u : 0;
    r.texture_mask = texture_mask;
    r.program_hash = hash;
    r.fetch_hash = fetch_hash; // (in the pair key even without a fetch shader)
    r.env = env;
    rec_pending_.push_back(r);
}

void DkRenderer::flush_records() {
    if (rec_mode_ == 0 || (rec_pending_.empty() && rec_pending_programs_.empty())) return;
    auto draws = std::make_shared<std::vector<latte::cache::DrawRecord>>(std::move(rec_pending_));
    auto programs = std::make_shared<std::vector<RecProgram>>(std::move(rec_pending_programs_));
    rec_pending_.clear();
    rec_pending_programs_.clear();
    rec_written_ += draws->size();
    rec_programs_written_ += programs->size();
    sd_writer().post([draws, programs] { // S3-X: the one SD writer; the programs first, then the records that name them
        char path[96];
        for (const RecProgram& p : *programs) {
            std::snprintf(path, sizeof path, "%s/p_%016llx.bin", kRecDir, static_cast<unsigned long long>(p.hash));
            struct stat st;
            if (stat(path, &st) == 0 && static_cast<size_t>(st.st_size) == p.bytes.size()) continue;
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(p.bytes.data(), 1, p.bytes.size(), f);
                std::fclose(f);
            }
        }
        if (draws->empty()) return;
        if (FILE* f = std::fopen(kRecDraws, "ab")) {
            std::fwrite(draws->data(), sizeof(latte::cache::DrawRecord), draws->size(), f);
            std::fclose(f);
        }
    });
}

// A guest range for the shaders: its offset in its region's storage buffers (latte/shader_abi.h, deko), or
// nothing (reads zeros) outside MEM2 and MEM1.
latte::abi::Buffer DkRenderer::buffer_descriptor(uint32_t address, uint32_t size, uint32_t stride) const {
    if (address == 0 || size == 0) return {0, 0, 0, stride};
    if (address >= layout::kMem2Base && address < layout::kMem2End) {
        return {address - layout::kMem2Base, deko_abi::kRegionMem2, std::min(size, layout::kMem2End - address), stride};
    }
    if (address >= layout::kMem1Base && address - layout::kMem1Base < layout::kMem1Size) {
        return {address - layout::kMem1Base, deko_abi::kRegionMem1,
                std::min(size, layout::kMem1Base + layout::kMem1Size - address), stride};
    }
    report_once("buffer outside MEM1/MEM2 (read as zeros)", address);
    return {0, 0, 0, stride};
}

// ----------------------------------------------------------------- textures and samplers (F2.4)

static_assert(sizeof(DkImageDescriptor) == kDescriptorBytes && sizeof(DkSamplerDescriptor) == kDescriptorBytes);

uint32_t DkRenderer::write_image_descriptor(const DkImageView& view) {
    if (free_descriptors_.empty() && image_descriptors_ >= kImageDescriptors) {
        report_once("out of image descriptors (the grey texture instead)", kImageDescriptors);
        return 0;
    }
    DkImageDescriptor d;
    dkImageDescriptorInitialize(&d, &view, false, false);
    uint32_t index; // F2.5s: freed ones first
    if (!free_descriptors_.empty()) {
        index = free_descriptors_.back();
        free_descriptors_.pop_back();
    } else {
        index = image_descriptors_++;
    }
    std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(descriptors_)) + index * kDescriptorBytes, &d, sizeof d);
    descriptors_written_ = true;
    return index;
}

// SQ_TEX_SAMPLER words 0-2 (gpu/vulkan/textures.cpp), the border colour and the depth compare of the shader.
uint32_t DkRenderer::sampler_index(const uint32_t words[3], const float border[4], bool compare) {
    uint32_t key_words[8] = {words[0], words[1], words[2], compare};
    const uint32_t border_type = (words[0] >> 22) & 3;
    if (border_type == 3) {
        for (int i = 0; i < 4; ++i) std::memcpy(&key_words[4 + i], &border[i], 4);
    }
    const uint64_t key = hash_u32s(key_words, 8);
    SamplerFast& sf = sampler_fast_[(key ^ (key >> 16)) & 63u];
    if (__builtin_expect(sf.valid && sf.key == key, 1)) return sf.index;
    if (auto it = samplers_.find(key); it != samplers_.end()) {
        sf = {key, it->second, true};
        return it->second;
    }
    if (sampler_descriptors_ >= kSamplerDescriptors) {
        report_once("out of sampler descriptors (a default sampler instead)", kSamplerDescriptors);
        return compare ? 1 : 0;
    }
    const auto wrap = [](uint32_t clamp) {
        switch (clamp) {
        case 0: return DkWrapMode_Repeat;
        case 1: return DkWrapMode_MirroredRepeat;
        case 2: return DkWrapMode_ClampToEdge;          // clamp to the last texel
        case 3: return DkWrapMode_MirrorClampToEdge;    // mirror once, last texel
        case 4: return DkWrapMode_Clamp;                // clamp, half border
        case 5: return DkWrapMode_MirrorClamp;          // mirror once, half border
        case 6: return DkWrapMode_ClampToBorder;
        default: return DkWrapMode_MirrorClampToBorder; // mirror once, border
        }
    };
    const uint32_t w0 = words[0], w1 = words[1];
    DkSampler smp;
    dkSamplerDefaults(&smp);
    smp.wrapMode[0] = wrap(w0 & 7);
    smp.wrapMode[1] = wrap((w0 >> 3) & 7);
    smp.wrapMode[2] = wrap((w0 >> 6) & 7);
    const uint32_t mag = (w0 >> 9) & 7, min = (w0 >> 12) & 7, mip = (w0 >> 17) & 3;
    smp.magFilter = (mag & 1) ? DkFilter_Linear : DkFilter_Nearest;
    smp.minFilter = (min & 1) ? DkFilter_Linear : DkFilter_Nearest;
    smp.mipFilter = mip == 2 ? DkMipFilter_Linear : mip == 1 ? DkMipFilter_Nearest : DkMipFilter_None;
    smp.lodClampMin = static_cast<float>(w1 & 0x3FF) / 64.0f;
    smp.lodClampMax = static_cast<float>((w1 >> 10) & 0x3FF) / 64.0f;
    smp.lodBias = static_cast<float>(static_cast<int32_t>(w1) >> 20) / 64.0f;
    const uint32_t aniso = (w0 >> 19) & 7;
    // P10: cap anisotropy at 4x (instead of 16x) to save Tegra X1 LPDDR4 bandwidth and TMU cycles.
    if ((mag >= 2 || min >= 2) && aniso > 0) smp.maxAnisotropy = static_cast<float>(1u << std::min(aniso, 2u));
    if (compare) {
        smp.compareEnable = true;
        smp.compareOp = compare_op(w0 >> 26);
    }
    float color[4] = {0, 0, 0, 0};
    if (border_type == 1) color[3] = 1;
    else if (border_type == 2) color[0] = color[1] = color[2] = color[3] = 1;
    else if (border_type == 3) std::memcpy(color, border, sizeof color);
    for (int i = 0; i < 4; ++i) smp.borderColor[i].value_f = color[i];
    DkSamplerDescriptor d;
    dkSamplerDescriptorInitialize(&d, &smp);
    const uint32_t index = sampler_descriptors_++;
    std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(descriptors_)) + kSamplerDescriptorsAt + index * kDescriptorBytes,
                &d, sizeof d);
    descriptors_written_ = true;
    samplers_.emplace(key, index);
    return index;
}

// The render target at `address` the GPU wrote last, if after the CPU last wrote the memory.
const Target* DkRenderer::newest_target(uint32_t address, bool depth) const {
    const auto it = targets_at_.find(address);
    if (it == targets_at_.end()) return nullptr;
    const Target* best = nullptr;
    for (const Target* t : it->second) {
        if (t->evicted) continue; // F2.5s
        if (t->depth == depth && t->written > t->overwritten && (best == nullptr || t->written > best->written)) best = t;
    }
    return best;
}

// A target is read as a texture: what was rendered into it since the last barrier is written out first.
void DkRenderer::note_target_read(const Target* t) {
    t->used_frame = frame_number_; // F2.5s
    if (t->written > image_barrier_at_) image_barrier_needed_ = true;
}

bool DkRenderer::make_texture_image(Texture& t, const TexResource& r) {
    DkImageLayoutMaker lm;
    dkImageLayoutMakerDefaults(&lm, device_);
    lm.type = image_type(r.dim);
    lm.format = t.f.format;
    lm.dimensions[0] = r.width;
    lm.dimensions[1] = r.height;
    lm.dimensions[2] = (r.dim == gx2::kDim3D || r.dim == gx2::kDim2DArray) ? r.depth : 1;
    uint32_t largest = std::max(r.width, r.height);
    if (r.dim == gx2::kDim3D) largest = std::max(largest, r.depth);
    const uint32_t most = 32 - static_cast<uint32_t>(std::countl_zero(largest)); // levels down to 1x1
    t.levels = std::min(r.last_level + 1, most);
    lm.mipLevels = t.levels;
    if (!t.f.compressed) lm.flags |= DkImageFlags_Usage2DEngine;
    if (!create_image(t.image, lm, &t.mem)) return false;
    DkImageView v;
    dkImageViewDefaults(&v, &t.image);
    for (int i = 0; i < 4; ++i) v.swizzle[i] = swizzle_of(r.sel[i]);
    v.mipLevelOffset = static_cast<uint8_t>(std::min(r.base_level, t.levels - 1));
    v.mipLevelCount = static_cast<uint8_t>(tex_level0_all_ ? 1 : t.levels - v.mipLevelOffset); // (F2.5j diagnostic)
    if (r.dim == gx2::kDim2DArray) {
        const uint32_t first = std::min(r.first_slice, r.depth - 1);
        v.layerOffset = static_cast<uint16_t>(first);
        v.layerCount = static_cast<uint16_t>(std::min(r.last_slice, r.depth - 1) - first + 1);
    }
    t.descriptor = write_image_descriptor(v);
    t.made = t.descriptor != 0;
    return t.made;
}

// F2.5c: the levels of a compressed texture from the render targets over them, one target texel per 4x4 block, as
// gpu/vulkan/textures.cpp (load_texture_from_targets) does; `level0` is the newest colour target at the texture's
// address, of the block's size. Levels without such a target keep what they had. Through a buffer: deko3d copies
// no image between compressed and uncompressed formats (the copy engine runs its copies one after another).
// b10 (G142): a texture whose blocks the GPU made (F2.5c) and whose target is gone. On the Wii U the blocks are in guest
// memory, so they stay valid until the CPU really writes it; here memory holds the untinted base (white clothes late in
// Arcade, G141). Kept while its memory hashes as at the copy (hashed again only after a CPU write or invalidation).
bool DkRenderer::keep_gpu_texture(Texture& t, const TexResource& r) {
    const gx2::Surface s = surface_of(r);
    bool same = true;
    if (t.dirty) {
        if (!guest_memory_committed(s.image, s.image_size) ||
            (s.mip_levels > 1 && !guest_memory_committed(s.mipmaps, s.mipmap_size))) {
            return true;
        }
        uint64_t h = hash_bytes_fast(guest_pointer(s.image), s.image_size);
        if (s.mip_levels > 1) h ^= hash_bytes_fast(guest_pointer(s.mipmaps), s.mipmap_size) * 31;
        ++gpu_kept_checks_;
        same = h == t.gpu_hash;
        if (same) t.dirty = false;
    }
    if (!t.gpu_orphan || !same) {
        const char* why = "no target at its address";
        if (const auto it = targets_at_.find(t.address); it != targets_at_.end() && !it->second.empty()) {
            uint32_t evicted = 0, overwritten = 0, other = 0;
            for (const Target* c : it->second) {
                if (c->depth) continue;
                if (c->evicted) ++evicted;
                else if (c->written <= c->overwritten) ++overwritten;
                else if (c->f.bytes != t.f.bytes) ++other;
            }
            why = overwritten ? "target marked overwritten by a CPU write or invalidation"
                  : evicted   ? "target evicted"
                  : other     ? "newest target of another texel size"
                              : "no colour target";
        }
        if (!same) ++gpu_changed_;
        else ++gpu_orphaned_;
        if (gpu_orphans_reported_ < 400) {
            ++gpu_orphans_reported_;
            std::fprintf(stderr,
                         "ttt2: deko3d: GPU-made texture 0x%08X %ux%u format 0x%03X at frame %llu: %s; memory %s (b10)\n",
                         uint32_t{s.image}, r.width, r.height, r.format, static_cast<unsigned long long>(frame_number_),
                         why, same ? "unchanged: blocks kept" : "changed: loaded from memory");
        }
    }
    if (!same) {
        t.gpu_made = false;
        t.gpu_orphan = false;
        return false;
    }
    t.gpu_orphan = true;
    ++gpu_kept_binds_;
    return true;
}

bool DkRenderer::blocks_from_targets(Texture& t, const TexResource& r, const Target* level0) {
    const host::nx::RcScope rc_scope_(host::nx::kRcTexBlocks); // S2-V
    if (!t.made && !make_texture_image(t, r)) return false;
    if (blocks_one_level_ && !t.level0_only) { // F2.5e A/B: a descriptor over level 0 alone
        DkImageView v;
        dkImageViewDefaults(&v, &t.image);
        for (int i = 0; i < 4; ++i) v.swizzle[i] = swizzle_of(r.sel[i]);
        v.mipLevelOffset = 0;
        v.mipLevelCount = 1;
        t.descriptor = write_image_descriptor(v);
        t.level0_only = true;
    }
    const gx2::Surface s = surface_of(r);
    // S2-X: with the level-0 descriptor (F2.5e) levels 1+ are never sampled: they are not looked up nor copied
    const uint32_t levels = blocks_one_level_ ? 1u : std::min<uint32_t>({t.levels, s.mip_levels, 14u});
    const Target* sources[14] = {};
    uint64_t newest = 0;
    uint32_t found = 0;
    for (uint32_t level = 0; level < levels; ++level) {
        const uint32_t a =
            level == 0 ? uint32_t{s.image} : s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
        const Target* c = level == 0 ? level0 : newest_target(a, false);
        if (c == nullptr || c->f.bytes != t.f.bytes) continue;
        sources[level] = c;
        newest = std::max(newest, c->written);
        ++found;
    }
    if (t.copied_from == level0 && t.copied_at >= newest) return true;
    for (uint32_t level = 0; level < levels; ++level) {
        const Target* c = sources[level];
        if (c == nullptr) continue;
        const uint32_t width = std::max(1u, r.width >> level), height = std::max(1u, r.height >> level);
        const uint32_t ew = (width + 3) / 4, eh = (height + 3) / 4;
        const uint32_t cw = std::min(ew, c->pitch), ch = std::min(eh, c->height);
        const uint32_t row = cw * t.f.bytes, bytes = row * ch;
        DkGpuAddr gpu = 0;
        if (bytes <= kUploadInArena) {
            if (arena(bytes, 256, gpu) == nullptr) continue;
        } else {
            const uint32_t size = (bytes + DK_MEMBLOCK_ALIGNMENT - 1) & ~(DK_MEMBLOCK_ALIGNMENT - 1);
            DkMemBlock b = make_block(size, DkMemBlockFlags_GpuCached, nullptr);
            if (b == nullptr) {
                report_once("no memory to copy a compressed texture level from a target, bytes", bytes);
                continue;
            }
            cmd();
            slots_[slot_].garbage.push_back(b);
            gpu = dkMemBlockGetGpuAddr(b);
        }
        DkCmdBuf cb = cmd(); // (after the buffer: arena() may have moved to the next slot)
        flush_pending_copy(cb, &t);
        flush_pending_copy(cb, c);
        nx_barrier(cb, DkBarrier_Fragments, 0); // its rendering, and earlier reads of the texture, done
        DkImageView src, dst;
        dkImageViewDefaults(&src, &c->image);
        dkImageViewDefaults(&dst, &t.image);
        dst.mipLevelOffset = static_cast<uint8_t>(level);
        {
            RingEntry& e = ring_push();
            e.texture_address = uint32_t{s.image};
            e.texture_level = level;
            e.copy_gpu = gpu;
            e.copy_bytes = bytes;
            e.count = cw << 16 | ch;
            e.target = c->address;
        }
        const DkCopyBuf buffer = {gpu, row, bytes};
        const DkImageRect blocks = {0, 0, 0, cw, ch, 1};
        dkCmdBufCopyImageToBuffer(cb, &src, &blocks, &buffer, 0);
        const DkImageRect texels = {0, 0, 0, cw == ew ? width : cw * 4, ch == eh ? height : ch * 4, 1};
        dkCmdBufCopyBufferToImage(cb, &buffer, &dst, &texels, 0);
        if (mip_check_on_ && mip_checks_made_ < kMipChecks) mip_check(cb, *c, t, r, level, cw, ch, texels); // F2.5k
    }
    if (tex_reports_ && tex_blocks_reported_ < 100) {
        ++tex_blocks_reported_;
        std::fprintf(stderr,
                     "ttt2: deko3d: texture 0x%08X %ux%u format 0x%03X from render targets: %u of %u levels (level 0 "
                     "from format 0x%03X %ux%u)\n",
                     uint32_t{s.image}, r.width, r.height, r.format, found, levels, level0->format, level0->pitch,
                     level0->height);
        // F2.5e: what each level took, to find why levels 1+ show noise (expected size, target size, stamp, target address)
        for (uint32_t level = 0; level < levels; ++level) {
            const Target* c = sources[level];
            const uint32_t ew = (std::max(1u, r.width >> level) + 3) / 4, eh = (std::max(1u, r.height >> level) + 3) / 4;
            if (c == nullptr) {
                std::fprintf(stderr, "ttt2: deko3d:    level %u: no target (expected %ux%u blocks)\n", level, ew, eh);
            } else {
                std::fprintf(stderr,
                             "ttt2: deko3d:    level %u: target 0x%08X %ux%u format 0x%03X (expected %ux%u blocks), written %llu (level 0: %llu)\n",
                             level, c->address, c->pitch, c->height, c->format, ew, eh, static_cast<unsigned long long>(c->written),
                             static_cast<unsigned long long>(level0->written));
            }
        }
    }
    mark_copy(&t);
    for (uint32_t level = 0; level < levels; ++level) mark_copy(sources[level]);
    if (!lazy_barrier_) uploads_pending_ = true;
    t.copied_from = level0;
    t.copied_at = newest;
    t.loaded = false;
    ++tex_block_copies_;
    if (keep_gpu_tex_ && guest_memory_committed(s.image, s.image_size) &&
        (s.mip_levels <= 1 || guest_memory_committed(s.mipmaps, s.mipmap_size))) { // b10
        uint64_t h = hash_bytes_fast(guest_pointer(s.image), s.image_size);
        if (s.mip_levels > 1) h ^= hash_bytes_fast(guest_pointer(s.mipmaps), s.mipmap_size) * 31;
        t.gpu_hash = h;
        t.gpu_made = true;
        t.gpu_orphan = false;
        t.dirty = false; // memory checked just now
    }
    return true;
}

// Detiles the texture from guest memory and uploads it, when its memory changed (or it was never loaded).
bool DkRenderer::load_texture(Texture& t, const TexResource& r) {
    const host::nx::RcScope rc_scope_(host::nx::kRcTexLoad); // S2-V
    if (t.loaded && !t.dirty && t.copied_from == nullptr) return true;
    const gx2::Surface s = surface_of(r);
    if (!guest_memory_committed(s.image, s.image_size) ||
        (s.mip_levels > 1 && !guest_memory_committed(s.mipmaps, s.mipmap_size))) {
        report_once("texture outside committed guest memory, at", uint32_t{s.image});
        t.dirty = false;
        return t.made;
    }
    host::nx::ft(host::nx::kFtTexBegin, uint32_t{s.image});
    if (t.load_path == 0) t.load_path = texfast_mode_ == 2 ? static_cast<uint8_t>(1 + (texfast_next_++ & 1)) : texfast_mode_ ? 2 : 1;
    const bool fast = t.load_path == 2; // S2-U
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t h;
    if (fast) {
        h = hash_bytes_fast(guest_pointer(s.image), s.image_size);
        if (s.mip_levels > 1) h ^= hash_bytes_fast(guest_pointer(s.mipmaps), s.mipmap_size) * 31;
    } else {
        h = hash_bytes(guest_pointer(s.image), s.image_size);
        if (s.mip_levels > 1) h ^= hash_bytes(guest_pointer(s.mipmaps), s.mipmap_size) * 31;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double check_s = std::chrono::duration<double>(t1 - t0).count();
    tf_hash_bytes_[fast] += uint32_t{s.image_size} + (s.mip_levels > 1 ? uint32_t{s.mipmap_size} : 0u);
    tf_hash_s_[fast] += check_s;
    tex_check_seconds_ += check_s;
    ff_tex_s_ += check_s;
    ++tex_checks_;
    t.dirty = false;
    const bool unchanged = t.loaded && t.copied_from == nullptr && h == t.hash;
    host::nx::ft(host::nx::kFtTexHashed, unchanged ? 1u : 0u);
    host::nx::ft(host::nx::kFtTexHash, static_cast<uint32_t>(h ^ (h >> 32))); // G154
    if (unchanged) return true;
    const bool in_use = t.made; // recorded or running draws may sample the image: they finish first
    if (!t.made && !make_texture_image(t, r)) {
        host::nx::ft(host::nx::kFtTexEnd, 0);
        return false;
    }
    size_t loaded_bytes = 0;
    // S2-W: which way the fast path writes the levels that need no CPU afterwards (fixed per texture)
    if (fast && t.direct_path == 0)
        t.direct_path = texdirect_mode_ == 2 ? static_cast<uint8_t>(1 + (texdirect_next_++ & 1)) : texdirect_mode_ ? 2 : 1;
    uint32_t way_used = 0; // S2-W: 1 scratch, 2 direct, 0 neither (some level needed the CPU or the old path)
    bool way_mixed = false;

    const uint32_t hw = r.format & 0x3F;
    const uint32_t block = t.f.compressed ? 4 : 1;
    const uint32_t first_non_macro = (s.swizzle >> 16) & 0xFF;
    const uint32_t levels = std::min<uint32_t>({t.levels, s.mip_levels, 14u});
    for (uint32_t level = 0; level < levels; ++level) {
        const auto l0 = std::chrono::steady_clock::now(); // S2-W
        const uint32_t width = std::max(1u, r.width >> level), height = std::max(1u, r.height >> level);
        const uint32_t ew = (width + block - 1) / block, eh = (height + block - 1) / block;
        const uint32_t slices = r.dim == gx2::kDim3D ? std::max(1u, r.depth >> level) : r.depth;
        const size_t bytes = size_t{ew} * eh * slices * t.f.bytes;
        const gx2::SurfaceInfo li = gx2::surface_info(s, level);
        const uint32_t level_address =
            level == 0 ? uint32_t{s.image} : s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
        const uint32_t swizzle = gx2::is_macro_tiled(li.tile_mode) && level < first_non_macro ? (s.swizzle & 0x700) : 0;
        TiledLevel tl{};
        tl.data = guest_pointer(level_address);
        tl.base256b = (level_address | swizzle) >> 8;
        tl.tile_mode = li.tile_mode;
        tl.bpp = li.bpp;
        tl.pitch = li.pitch;
        tl.height = li.height;
        tl.slices = std::max(li.depth, 1u);
        tl.samples = 1;
        tl.depth = r.depth_tiles;
        // S2-U: the fast path detiles straight into the upload memory, unless the level needs the CPU afterwards (the
        // 24-bit depth conversion, the report below) or a check.
        const bool report = tex_reports_ && level == 0 && !in_use && tex_reported_ < 300; // first load, first 300 (S2-X: TTT2_NX_TEX_REPORTS=1)
        const bool plain = fast && hw != fmt::k8_24 && !report && !texfast_check_; // S2-W: no CPU work after the detile
        const bool direct = plain && t.direct_path == 2;
        const uint32_t way = plain ? (direct ? 2u : 1u) : 0u;
        if (level == 0) way_used = way;
        else if (way != way_used) way_mixed = true;
        double detile_s = 0;
        if (!plain) {
            scratch_.resize(bytes);
            if (fast) detile_fast(tl, ew, eh, 0, slices, scratch_.data());
            else detile(tl, ew, eh, 0, slices, scratch_.data());
            if (fast && texfast_check_) {
                std::vector<uint8_t> slow(bytes);
                detile(tl, ew, eh, 0, slices, slow.data());
                ++tf_checked_;
                if (std::memcmp(slow.data(), scratch_.data(), bytes) != 0 && tf_bad_++ < 20)
                    std::fprintf(stderr, "ttt2: deko3d: S2-U: MISMATCH texture 0x%08X level %u %ux%u tile mode %u bpp %u\n",
                                 uint32_t{s.image}, level, ew, eh, tl.tile_mode, tl.bpp);
            }
        }
        if (report) {
            ++tex_reported_;
            size_t nonzero = 0;
            for (size_t i = 0; i < bytes; ++i) nonzero += scratch_[i] != 0;
            std::fprintf(stderr,
                         "ttt2: deko3d: texture 0x%08X %ux%ux%u dim %u format 0x%03X tile mode %u, %u levels, sel %u%u%u%u: "
                         "%zu of %zu bytes not zero\n",
                         uint32_t{s.image}, r.width, r.height, r.depth, r.dim, r.format, r.tile_mode, t.levels, r.sel[0],
                         r.sel[1], r.sel[2], r.sel[3], nonzero, bytes);
        }
        if (hw == fmt::k8_24) { // 24-bit unorm depth in the low bits, as a float
            auto* v = reinterpret_cast<uint32_t*>(scratch_.data());
            for (size_t i = 0; i < bytes / 4; ++i) {
                const float d = static_cast<float>(v[i] & 0xFFFFFF) / 16777215.0f;
                std::memcpy(&v[i], &d, 4);
            }
        }
        DkGpuAddr gpu = 0;
        uint8_t* staging = nullptr;
        if (plain && !direct) { // S2-W: detile into scratch_ (cached), timed apart from the setup
            const auto d0 = std::chrono::steady_clock::now();
            scratch_.resize(bytes);
            detile_fast(tl, ew, eh, 0, slices, scratch_.data());
            detile_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
        }
        if (bytes <= kUploadInArena) {
            staging = arena(static_cast<uint32_t>(bytes), 256, gpu);
        } else {
            const uint32_t size =
                static_cast<uint32_t>((bytes + DK_MEMBLOCK_ALIGNMENT - 1) & ~size_t{DK_MEMBLOCK_ALIGNMENT - 1});
            DkMemBlock b = make_block(size, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, nullptr);
            if (b == nullptr) {
                report_once("no memory to upload a texture level, bytes", static_cast<uint32_t>(bytes));
                break;
            }
            cmd();
            slots_[slot_].garbage.push_back(b);
            staging = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(b));
            gpu = dkMemBlockGetGpuAddr(b);
        }
        const auto c0 = std::chrono::steady_clock::now(); // S2-W: the setup ends here (minus a scratch detile)
        if (direct) detile_fast(tl, ew, eh, 0, slices, staging);
        else std::memcpy(staging, scratch_.data(), bytes);
        if (plain) {
            const auto c1 = std::chrono::steady_clock::now();
            const int k = direct ? 1 : 0;
            const double w = std::chrono::duration<double>(c1 - c0).count();
            td_prep_s_[k] += std::chrono::duration<double>(c0 - l0).count() - detile_s;
            if (direct) td_detile_s_[k] += w;
            else td_detile_s_[k] += detile_s, td_copy_s_[k] += w;
            ++td_levels_[k];
            td_bytes_[k] += bytes;
        }
        DkCmdBuf c = cmd();
        if (in_use && level == 0) {
            const bool busy = !smart_tex_barrier_ ||
                              (t.last_bound_sub > completed_.load(std::memory_order_acquire) &&
                               t.last_bound_barrier_seq == full_barrier_seq_);
            if (busy) nx_barrier(c, DkBarrier_Full, 0);
            else flush_pending_copy(c, &t);
        } else if (level == 0) {
            flush_pending_copy(c, &t);
        }
        DkImageView v;
        dkImageViewDefaults(&v, &t.image);
        v.mipLevelOffset = static_cast<uint8_t>(level);
        const bool layered = r.dim == gx2::kDim3D || r.dim == gx2::kDim2DArray || r.dim == gx2::kDimCube;
        const DkImageRect rect = {0, 0, 0, width, height, layered ? slices : 1};
        const DkCopyBuf src = {gpu, ew * t.f.bytes, ew * t.f.bytes * eh};
        dkCmdBufCopyBufferToImage(c, &src, &v, &rect, 0);
        tex_load_bytes_ += bytes;
        loaded_bytes += bytes;
    }
    t.hash = h;
    t.loaded = true;
    t.copied_from = nullptr;
    mark_copy(&t);
    if (!lazy_barrier_) uploads_pending_ = true;
    ++tex_loads_;
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    tex_load_seconds_ += load_s;
    ff_tex_s_ += load_s;
    ++ff_tex_loads_;
    if (way_used != 0) ++td_n_[way_used - 1]; // S2-W
    host::nx::ft(host::nx::kFtTexPath, way_mixed ? 0u : way_used);
    ++tf_n_[fast];
    tf_load_bytes_[fast] += loaded_bytes;
    tf_load_s_[fast] += load_s;
    host::nx::ft(host::nx::kFtTexEnd, static_cast<uint32_t>(loaded_bytes));
    return true;
}

// The image descriptor for a texture resource (0: the grey texture). F2.5d: a texture that gives another descriptor
// or comes from somewhere else than at its previous bind is counted (and the first 120 reported): flicker hunt.
uint32_t DkRenderer::texture_handle(const uint32_t words[7]) {
    tex_current_ = nullptr;
    const uint32_t h = resolve_texture(words);
    Texture* t = tex_current_;
    if (t == nullptr) return h;
    uint8_t path = kPathMemory;
    if (h == 0) path = kPathGrey;
    else if (t->alias != nullptr && h == t->alias_descriptor) path = kPathAlias;
    else if (t->copied_from != nullptr && !t->loaded) path = t->f.compressed ? kPathBlocks : kPathCopy;
    if (t->last_path != kPathNone && (t->last_handle != h || t->last_path != path)) {
        ++tex_flips_;
        if (tex_reports_ && tex_flips_reported_ < 400) { // b10: 120 -> 400; gated behind TTT2_NX_TEX_REPORTS
            ++tex_flips_reported_;
            const TexResource r = decode_resource(words);
            std::fprintf(stderr,
                         "ttt2: deko3d: texture 0x%08X %ux%u format 0x%03X changed at frame %llu (last bound at %llu): "
                         "%s (descriptor %u) -> %s (descriptor %u)\n",
                         r.base, r.width, r.height, r.format, static_cast<unsigned long long>(frame_number_),
                         static_cast<unsigned long long>(t->last_frame), kPathNames[t->last_path], t->last_handle,
                         kPathNames[path], h);
        }
    }
    if (h != 0) {
        t->last_bound_sub = submitted_ + 1;
        t->last_bound_barrier_seq = full_barrier_seq_;
    }
    t->last_handle = h;
    t->last_path = path;
    t->last_frame = frame_number_;
    return h;
}

uint32_t DkRenderer::resolve_texture(const uint32_t words[7]) {
    const uint64_t key = hash_u32s(words, 7);
    TexFast& tf = tex_fast_[(key ^ (key >> 16)) & 255u];
    Texture* cached = (tf.tex != nullptr && tf.key == key) ? tf.tex : nullptr;
    if (cached == nullptr) {
        auto& entry = textures_[key];
        if (!entry) {
            const TexResource r0 = decode_resource(words);
            auto t = std::make_unique<Texture>();
            std::copy(words, words + 7, t->words.begin());
            t->address = gx2::is_macro_tiled(r0.tile_mode) ? (r0.base & ~0x700u) : r0.base;
            t->f = dk::texture_format(r0.format);
            if (t->f.format != DkImageFormat_None) {
                const gx2::Surface s = surface_of(r0);
                t->memory[0][0] = s.image;
                t->memory[0][1] = s.image + s.image_size;
                t->memory[1][0] = s.mipmaps;
                t->memory[1][1] = s.mip_levels > 1 ? uint32_t{s.mipmaps} + s.mipmap_size : uint32_t{s.mipmaps};
                for (const auto& range : t->memory) {
                    if (range[1] > range[0]) {
                        for_pages(range[0], range[1], [&](uint32_t page) { texture_pages_[page].push_back(t.get()); });
                    }
                }
            }
            entry = std::move(t);
        }
        cached = entry.get();
        tf = {key, cached};
    }
    if (__builtin_expect(!std::equal(cached->words.begin(), cached->words.end(), words), 0)) {
        report_once("texture key collision (the grey texture instead), at", words[2] << 8);
        return 0;
    }
    Texture& t = *cached;
    tex_current_ = &t;
    // P10: fast path for static textures whose address has never been a render target (skips decode_resource
    // and 3 targets_at_ hash lookups on ~90% of the ~1000 texture binds per frame).
    if (__builtin_expect(t.loaded && t.made && !t.dirty && t.descriptor != 0 &&
                         !target_bloom_may_contain(t.address), 1)) {
        return t.descriptor;
    }
    const TexResource r = decode_resource(words);
    if (t.f.format == DkImageFormat_None) {
        report_once("unsupported texture format (the grey texture instead)", r.format);
        NX_STAT(++tex_null_);
        return 0;
    }
    if (r.dim == gx2::kDim2DMsaa || r.dim == gx2::kDim2DMsaaArray || r.dim == gx2::kDim1DArray) {
        report_once("unsupported texture dimension (the grey texture instead)", r.dim);
        NX_STAT(++tex_null_);
        return 0;
    }
    const uint32_t hw = r.format & 0x3F;
    const uint32_t address = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
    const auto alias = [&](const Target* target, DkImageFormat format, bool one_d = false) {
        if (t.alias != target || t.alias_format != format || t.alias_one_d != one_d) {
            // F2.5s: one descriptor per target and format, written once (before: a new one at every change).
            uint32_t d = 0;
            for (const auto& a : t.aliases) {
                if (a.target == target && a.format == format && a.one_d == one_d) d = a.descriptor;
            }
            if (d == 0) {
                DkImageView v;
                dkImageViewDefaults(&v, &target->image);
                if (format != DkImageFormat_None) v.format = format;
                if (one_d) v.type = DkImageType_1D; // G142 d (scbl-nx 6f92377)
                for (int i = 0; i < 4; ++i) v.swizzle[i] = swizzle_of(r.sel[i]);
                d = write_image_descriptor(v);
                if (d != 0) t.aliases.push_back({target, format, d, one_d});
            }
            t.alias_descriptor = d;
            t.alias = target;
            t.alias_format = format;
            t.alias_one_d = one_d;
        }
        note_target_read(target);
        NX_STAT(++tex_aliases_);
        return t.alias_descriptor;
    };
    // A depth buffer read as a texture: sampled where it is (a depth compare needs a depth image).
    if (hw == fmt::k8_24 || hw == fmt::k8_24Float || hw == fmt::k32Float || hw == fmt::k16 || hw == fmt::kX24_8_32Float) {
        if (const Target* d = newest_target(address, true)) {
            const bool compatible = (hw == fmt::k16) == (d->f.format == DkImageFormat_Z16) && hw != fmt::kX24_8_32Float;
            // G147 b: a texture smaller than the buffer (DOF and glare: 512x360 of 512x368, 240x180 of 256x192) reads
            // its part, copied; the whole buffer stretched it and sampled the unrendered edge (bands in b13).
            if (compatible && r.dim == gx2::kDim2D && depth_part_on_ && (r.width != d->pitch || r.height != d->height) &&
                r.width <= d->pitch && r.height <= d->height) {
                if (const Target* p = depth_part(d, r.width, r.height)) {
                    ++depth_part_binds_;
                    return alias(p, DkImageFormat_None);
                }
            }
            if (compatible && r.dim == gx2::kDim2D) return alias(d, DkImageFormat_None);
            report_once("texture over a depth buffer of another format or dimension, texture format", r.format);
        }
    }
    // F2.5c: a compressed texture over render targets of its block size (compressed on the GPU by the title).
    if (blocks_from_targets_on_ && t.f.compressed && r.dim == gx2::kDim2D) {
        if (const Target* c = newest_target(address, false); c && c->f.bytes == t.f.bytes) {
            if (blocks_from_targets(t, r, c)) {
                t.gpu_orphan = false;
                return t.descriptor;
            }
        }
        // b10 (G142): no usable target now; the blocks the GPU made stay while memory has not changed
        if (keep_gpu_tex_ && t.gpu_made && t.made && t.descriptor != 0 && keep_gpu_texture(t, r)) return t.descriptor;
    }
    // A render target at its address, newer than the memory: sampled where it is when the sizes match, else its
    // level 0 is copied into the texture's own image.
    const Target* in_place = newest_target(address, false);
    if (diag_memory_ && in_place && !t.f.compressed && in_place->f.bytes == t.f.bytes && r.dim == gx2::kDim2D) {
        diag_reads_ |= kWouldReadTarget; // F2.5n category 4: guest memory instead
        in_place = nullptr;
    }
    // G142 d (scbl-nx 6f92377): a 1D texture over a render target. Before, it fell to guest memory (which the GPU never
    // writes here: an old value or 0). Blacklist samples its 2x1 luminance and 1x1 exposure targets this way; a 2D
    // view of them read 0. A one-texel-high target gets a 1D view. [dev] TTT2_NX_TARGET_1D=0: memory, as before.
    if (in_place && r.dim == gx2::kDim1D) {
        report_once("1D texture over a render target (G142 d), target height", in_place->height);
        if (target_1d_ && !t.f.compressed && in_place->f.bytes == t.f.bytes && in_place->height == 1) {
            ++tex_1d_targets_;
            return alias(in_place, in_place->f.format != t.f.format ? t.f.format : DkImageFormat_None, true);
        }
    }
    if (const Target* c = in_place; c && !t.f.compressed && c->f.bytes == t.f.bytes && r.dim == gx2::kDim2D) {
        // F2.5h: its levels 1+ from the targets over them, and a view from its base level, as Vulkan does
        // (load_texture_from_targets); the target in place has level 0 only.
        const gx2::Surface s = surface_of(r);
        const uint32_t levels = std::min<uint32_t>({r.last_level + 1, s.mip_levels, 14u});
        const Target* sources[14] = {c};
        bool more = false; // (a base level without targets over the levels keeps the old view of level 0)
        for (uint32_t level = 1; level < levels; ++level) {
            const uint32_t a = s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
            const Target* m = newest_target(a, false);
            if (m == nullptr || m->f.bytes != t.f.bytes) continue;
            if (m->pitch < std::max(1u, r.width >> level) || m->height < std::max(1u, r.height >> level)) continue;
            sources[level] = m;
            more = true;
        }
        if (!more && c->pitch == r.width && c->height == r.height) {
            return alias(c, c->f.format != t.f.format ? t.f.format : DkImageFormat_None);
        }
        if (c->pitch >= r.width && c->height >= r.height) {
            if (!t.made && !make_texture_image(t, r)) return 0;
            uint64_t newest = 0;
            for (uint32_t level = 0; level < levels; ++level) {
                if (sources[level] != nullptr) newest = std::max(newest, sources[level]->written);
            }
            // Build 6: the draw's own colour target, already copied this frame: not again (TTT2_NX_FEEDBACK_COPY).
            bool own_target = false;
            if (feedback_once_ && t.copied_from == c && t.copied_frame == frame_number_ && draw_colors_ != nullptr &&
                (!feedback_same_ps_ || t.copied_ps == draw_ps_key_)) {
                for (uint32_t i = 0; i < draw_color_count_; ++i) own_target |= draw_colors_[i] == c;
            }
            if (own_target && t.copied_at < newest) ++feedback_skips_;
            if (!own_target && (t.copied_from != c || t.copied_at < newest)) {
                DkCmdBuf cb = cmd();
                flush_pending_copy(cb, &t);
                for (uint32_t level = 0; level < std::min(levels, t.levels); ++level) flush_pending_copy(cb, sources[level]);
                nx_barrier(cb, DkBarrier_Fragments, 0); // its rendering, and earlier reads of the texture, done
                uint32_t copied = 0;
                for (uint32_t level = 0; level < std::min(levels, t.levels); ++level) {
                    const Target* m = sources[level];
                    if (m == nullptr) continue;
                    note_target_read(m);
                    DkImageView src, dst;
                    dkImageViewDefaults(&src, &m->image);
                    dkImageViewDefaults(&dst, &t.image);
                    dst.mipLevelOffset = static_cast<uint8_t>(level);
                    const uint32_t lw = std::max(1u, r.width >> level);
                    const uint32_t lh = std::max(1u, r.height >> level);
                    const DkImageRect srect = {0, 0, 0, std::min(scaled_dim(lw, m->scale), m->img_w),
                                               std::min(scaled_dim(lh, m->scale), m->img_h), 1};
                    const DkImageRect drect = {0, 0, 0, lw, lh, 1};
                    if (srect.width == drect.width && srect.height == drect.height) {
                        dkCmdBufCopyImage(cb, &src, &srect, &dst, &drect, 0);
                    } else {
                        dkCmdBufBlitImage(cb, &src, &srect, &dst, &drect, DkBlitFlag_FilterLinear, 0);
                    }
                    ++copied;
                }
                if (tex_reports_ && more && tex_levels_reported_ < 60) {
                    ++tex_levels_reported_;
                    std::fprintf(stderr,
                                 "ttt2: deko3d: texture 0x%08X %ux%u format 0x%03X base level %u, %u levels: %u copied "
                                 "from targets (F2.5h)\n",
                                 uint32_t{s.image}, r.width, r.height, r.format, r.base_level, levels, copied);
                }
                mark_copy(&t);
                mark_copy(c);
                if (more) {
                    for (uint32_t level = 0; level < std::min(levels, t.levels); ++level) mark_copy(sources[level]);
                }
                if (!lazy_barrier_) uploads_pending_ = true;
                t.copied_from = c;
                t.copied_at = newest;
                t.copied_frame = frame_number_;
                t.copied_ps = draw_ps_key_;
                t.loaded = false;
                NX_STAT(++tex_copies_);
                if (more) ++tex_level_copies_;
            }
            return t.descriptor;
        }
    }
    if (!load_texture(t, r)) {
        NX_STAT(++tex_null_);
        return 0;
    }
    return t.descriptor;
}

void DkRenderer::mark_textures_dirty(uint32_t address, uint64_t end) {
    if (end - address > (64u << 20)) { // huge: every texture
        for (auto& [key, t] : textures_) {
            for (const auto& range : t->memory) {
                if (range[0] < end && range[1] > address) t->dirty = true;
            }
        }
        return;
    }
    for_pages(address, end, [&](uint32_t page) {
        const auto it = texture_pages_.find(page);
        if (it == texture_pages_.end()) return;
        for (Texture* t : it->second) {
            for (const auto& range : t->memory) {
                if (range[0] < end && range[1] > address) t->dirty = true;
            }
        }
    });
}

// A texture cache invalidation (SURFACE_SYNC): only a ranged one suggests changed data (titles flush the whole
// cache every frame; CPU writes come through cpu_wrote()).
void DkRenderer::invalidate(uint32_t address, uint32_t size, uint32_t coherency_flags) {
    const host::nx::RcScope rc_scope_(host::nx::kRcInvalidate); // S2-V
    if (size == 0 || !(coherency_flags & (1u << 23)) || size >= 0x80000000u) return;
    mark_textures_dirty(address, uint64_t{address} + size);
}

void DkRenderer::mark_indices_dirty(uint32_t address, uint64_t end) {
    if (idx_cache_.empty()) return;
    if (end - address > (64u << 20)) {
        for (auto& [k, e] : idx_cache_) e.dirty = true;
        return;
    }
    for_pages(address, end, [&](uint32_t page) {
        const auto it = idx_pages_.find(page);
        if (it == idx_pages_.end()) return;
        for (CachedIdx* e : it->second) {
            if (e->address < end && uint64_t{e->address} + e->guest_bytes > address) e->dirty = true;
        }
    });
}

void DkRenderer::cpu_wrote(uint32_t address, uint32_t size) {
    const host::nx::RcScope rc_scope_(host::nx::kRcCpuWrote); // S2-V
    host::nx::flush_guest_dcache(address, size);
    if (size == 0) return;
    const uint64_t end = uint64_t{address} + size;
    mark_textures_dirty(address, end);
    mark_indices_dirty(address, end);
    mark_programs_dirty(address, end); // G197
    // The CPU's data is newer than a render target over the same memory (a flush of everything says nothing).
    if (size < 0x10000000) {
        uint64_t now = 0;
        const auto mark = [&](Target* t) {
            if (t->evicted) return; // F2.5s
            const uint64_t t_end = uint64_t{t->address} + uint64_t{t->pitch} * t->height * t->f.bytes;
            if (t->address < end && t_end > address) {
                t->overwritten = now ? now : (now = ++stamp_);
                t->overwritten_frame = frame_number_;
            }
        };
        if (target_pages_on_ && end - address <= (64u << 20)) { // S3-ZB: only the targets on the written pages
            for_pages(address, end, [&](uint32_t page) {
                const auto it = target_pages_.find(page);
                if (it == target_pages_.end()) return;
                for (Target* t : it->second) mark(t);
            });
        } else {
            for (auto& t : targets_) mark(t.get());
        }
    }
}

// ----------------------------------------------------------------- F2.5n: live draw diagnostic

namespace {
constexpr const char* kDiagNames[host::nx::kDiagCategories] = {
    "normal",
    "skip draws that sample a colour target in place",
    "skip draws that sample a texture copied from a target (colour copy or compressed blocks)",
    "skip draws that sample a depth target (in place, also convert_depth's destination)",
    "colour targets (in place or copied) read from guest memory instead",
    "skip draws with blending",
    "skip draws that sample anything from a target (1 + 2 + 3)",
    "shader variants: the index n picks variants/ps_<key>_<n>.dksh where there is one",
    "skip the draws of one PS among all (G153, the debug menu's Skip PS)",
};
} // namespace

bool DkRenderer::diag_in(uint32_t reads, bool blends) const {
    switch (diag_category_) {
    case 1: return reads & kReadsColorInPlace;
    case 2: return reads & (kReadsCopied | kReadsBlocks);
    case 3: return reads & kReadsDepth;
    case 4: return reads & (kReadsColorInPlace | kReadsCopied | kWouldReadTarget);
    case 5: return blends;
    case 6: return reads & (kReadsColorInPlace | kReadsCopied | kReadsBlocks | kReadsDepth);
    case 8: return true; // G153
    default: return false;
    }
}

// The first draw of each PS new to the category: its shaders, targets and what each texture read.
void DkRenderer::diag_log_draw(uint32_t index, const Registers& regs, uint64_t vs_key, uint64_t ps_key, uint32_t reads,
                               bool blends, const Target* color0, const Target* depth) {
    char line[2048];
    int n = std::snprintf(line, sizeof line,
                          "ttt2: deko3d: diag (F2.5n) category %u PS #%u at frame %llu: VS %016llx PS %016llx (PS code 0x%08X); "
                          "reads 0x%X, blend %d; target 0x%08X",
                          diag_category_, index, static_cast<unsigned long long>(frame_number_),
                          static_cast<unsigned long long>(vs_key), static_cast<unsigned long long>(ps_key),
                          regs[reg::SQ_PGM_START_PS] << 8, reads, blends ? 1 : 0, color0 ? color0->address : 0);
    if (color0) {
        n += std::snprintf(line + n, sizeof line - n, " %ux%u fmt 0x%03X", color0->pitch, color0->height, color0->format);
    }
    n += std::snprintf(line + n, sizeof line - n, ", depth 0x%08X", depth ? depth->address : 0);
    for (uint32_t i = 0; i < diag_slot_count_ && n < static_cast<int>(sizeof line) - 200; ++i) {
        const DiagSlot& d = diag_slots_[i];
        n += std::snprintf(line + n, sizeof line - n, "; %s t%u 0x%08X %ux%u fmt 0x%03X %s", d.stage ? "ps" : "vs", d.slot,
                           d.base, d.width, d.height, d.format, kPathNames[d.path]);
        if (const Target* t = d.source) {
            n += std::snprintf(line + n, sizeof line - n,
                               " (target 0x%08X %ux%u fmt 0x%03X%s, written frame %llu, CPU wrote frame %llu%s)", t->address,
                               t->pitch, t->height, t->format, t->depth ? " depth" : "",
                               static_cast<unsigned long long>(t->written_frame),
                               static_cast<unsigned long long>(t->overwritten_frame),
                               t->overwritten > t->written ? ", memory newer" : "");
        }
    }
    std::fprintf(stderr, "%s\n", line);
}

// F2.5p: shader variant n of a PS, from the SD (see variants_).
const DkShader* DkRenderer::variant(const Shader& s, uint32_t n) {
    const uint64_t id = s.key ^ (uint64_t{n} << 56);
    if (auto it = variants_.find(id); it != variants_.end()) return it->second ? &it->second->shader : nullptr;
    std::unique_ptr<Variant>& slot = variants_[id];
    char path[160];
    std::snprintf(path, sizeof path, "%s/ps_%016llx_%u.dksh", kVariantsDir, static_cast<unsigned long long>(s.key), n);
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return nullptr;
    std::vector<uint8_t> data;
    uint8_t chunk[4096];
    for (size_t got; (got = std::fread(chunk, 1, sizeof chunk, f)) != 0;) data.insert(data.end(), chunk, chunk + got);
    std::fclose(f);
    DkshHeader h;
    if (data.size() < sizeof h) return nullptr;
    std::memcpy(&h, data.data(), sizeof h);
    const uint32_t at = (code_used_ + DK_SHADER_CODE_ALIGNMENT - 1) & ~(DK_SHADER_CODE_ALIGNMENT - 1);
    if (h.control_sz + h.code_sz > data.size() || at + h.code_sz + DK_SHADER_CODE_UNUSABLE_SIZE > kCodeMemory) {
        std::fprintf(stderr, "ttt2: deko3d: variant (F2.5p) %s: bad file or no room\n", path);
        return nullptr;
    }
    std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(code_)) + at, data.data() + h.control_sz, h.code_sz);
    code_used_ = at + h.code_sz;
    code_loaded_ = true;
    auto v = std::make_unique<Variant>();
    v->control.assign(data.begin(), data.begin() + h.control_sz);
    DkShaderMaker sm;
    dkShaderMakerDefaults(&sm, code_, at);
    sm.control = v->control.data();
    dkShaderInitialize(&v->shader, &sm);
    std::fprintf(stderr, "ttt2: deko3d: variant (F2.5p) %s loaded (%u bytes of code; the original has %u)\n", path,
                 h.code_sz, s.code_size);
    slot = std::move(v);
    return &slot->shader;
}

// Once per frame: the controller's choice (host/switch/diag.h), logged with the wall clock (screenshots' names).
void DkRenderer::diag_poll() {
    uint32_t raw = host::nx::g_draw_diag.load(std::memory_order_relaxed);
    // G153: the debug menu's Skip PS (k > 0) runs category 8 with index k, unless ZL + R3 chose a category.
    auto& ds = host::nx::debug_state();
    if (const int k = ds.skip_ps.load(std::memory_order_relaxed); (raw & 0xFF) == 0 && k > 0) {
        raw = 8u | (static_cast<uint32_t>(std::min(k, 255)) << 8);
    }
    const bool group = (raw & 0xFF) == 8 && ds.skip_ps_group.load(std::memory_order_relaxed);
    if (group != diag_group_) {
        diag_group_ = group;
        diag_raw_ = ~0u; // (logged below as a change)
    }
    const bool all = diag_category_ == 8;
    ds.ps_seen.store(all ? static_cast<uint32_t>(diag_keys_.size()) : 0u, std::memory_order_relaxed);
    ds.skip_ps_key.store(all && diag_index_ != 0 && diag_index_ <= diag_keys_.size() ? diag_keys_[diag_index_ - 1] : 0,
                         std::memory_order_relaxed);
    if (raw == diag_raw_) return;
    diag_raw_ = raw;
    const uint32_t category = std::min<uint32_t>(raw & 0xFF, host::nx::kDiagCategories - 1);
    if (category != diag_category_) {
        diag_keys_.clear();
        diag_key_draws_.clear();
    }
    diag_category_ = category;
    diag_index_ = (raw >> 8) & 0xFF;
    const std::time_t now = std::time(nullptr);
    char when[16];
    std::strftime(when, sizeof when, "%H:%M:%S", std::localtime(&now));
    char which[400] = "all its draws";
    if (diag_index_ != 0 && diag_index_ <= diag_keys_.size()) {
        int n = std::snprintf(which, sizeof which, "PS #%u = %016llx", diag_index_,
                              static_cast<unsigned long long>(diag_keys_[diag_index_ - 1]));
        // G153: the menu's group of 10, every key in it
        for (uint32_t i = diag_index_; diag_group_ && i < diag_index_ + 9 && i < diag_keys_.size(); ++i) {
            n += std::snprintf(which + n, sizeof which - n, ", #%u = %016llx", i + 1,
                               static_cast<unsigned long long>(diag_keys_[i]));
        }
    } else if (diag_index_ != 0) {
        std::snprintf(which, sizeof which, "PS #%u (not seen yet: none)", diag_index_);
    }
    std::fprintf(stderr, "ttt2: deko3d: diag (F2.5n) %s, frame %llu: category %u (%s), %s\n", when,
                 static_cast<unsigned long long>(frame_number_), diag_category_, kDiagNames[diag_category_], which);
}

// F2.5o: every render target the frame being presented wrote (at least 64x64), copied as the deko3d image stores it
// (packed rows, its own texel size: ZF32_X24S8 is 8 bytes) to logs/dumps/, synchronously (the title stalls for it).
// Names: f<frame>_<address>_<width>x<height>_gx2-<format>_dk<deko format>_<c|d>.raw.
void DkRenderer::dump_targets() {
    mkdir(kDumpsDir, 0777);
    wait_for(flush());
    const auto texel = [](const Target& t) -> uint32_t {
        switch (t.f.format) {
        case DkImageFormat_Z16: return 2;
        case DkImageFormat_ZF32: case DkImageFormat_Z24X8: case DkImageFormat_Z24S8: return 4;
        case DkImageFormat_ZF32_X24S8: return 8;
        default: return std::max<uint32_t>(t.f.bytes, 1);
        }
    };
    constexpr size_t kMaxBytes = 128u << 20;
    size_t total = 0;
    uint32_t files = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& owned : targets_) {
        const Target& t = *owned;
        if (t.evicted || t.written_frame != frame_number_ || t.pitch < 64 || t.height < 64) continue;
        const size_t bytes = static_cast<size_t>(t.pitch) * t.height * texel(t);
        if (total + bytes > kMaxBytes) {
            std::fprintf(stderr, "ttt2: deko3d: dump (F2.5o): 0x%08X %ux%u left out (over %zu MiB)\n", t.address, t.pitch,
                         t.height, kMaxBytes >> 20);
            continue;
        }
        const uint32_t size = static_cast<uint32_t>((bytes + DK_MEMBLOCK_ALIGNMENT - 1) & ~(DK_MEMBLOCK_ALIGNMENT - 1));
        DkMemBlock block = make_block(size, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached, nullptr);
        if (block == nullptr) {
            std::fprintf(stderr, "ttt2: deko3d: dump (F2.5o): no memory for 0x%08X (%zu bytes)\n", t.address, bytes);
            continue;
        }
        DkCmdBuf c = cmd();
        nx_barrier(c, DkBarrier_Full, DkInvalidateFlags_Image);
        DkImageView view;
        dkImageViewDefaults(&view, &t.image);
        const DkImageRect rect = {0, 0, 0, t.pitch, t.height, 1};
        const DkCopyBuf to = {dkMemBlockGetGpuAddr(block), 0, 0};
        dkCmdBufCopyImageToBuffer(c, &view, &rect, &to, 0);
        wait_for(flush());
        auto* data = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(block));
        armDCacheFlush(data, size);
        char path[160];
        std::snprintf(path, sizeof path, "%s/f%llu_%08X_%ux%u_gx2-%03X_dk%d_%c.raw", kDumpsDir,
                      static_cast<unsigned long long>(frame_number_), t.address, t.pitch, t.height, t.format,
                      static_cast<int>(t.f.format), t.depth ? 'd' : 'c');
        bool ok = false;
        if (FILE* f = std::fopen(path, "wb")) {
            ok = std::fwrite(data, 1, bytes, f) == bytes;
            std::fclose(f);
        }
        uint32_t nonzero = 0, first = 0;
        words_summary(data, bytes, nonzero, first);
        dkMemBlockDestroy(block);
        std::fprintf(stderr, "ttt2: deko3d: dump (F2.5o): %s %s (%zu bytes; %u words not zero, first 0x%08X; written frame %llu)\n",
                     path + std::strlen(kDumpsDir) + 1, ok ? "written" : "NOT written", bytes, nonzero, first,
                     static_cast<unsigned long long>(t.written_frame));
        total += bytes;
        ++files;
    }
    const std::time_t now = std::time(nullptr);
    char when[16];
    std::strftime(when, sizeof when, "%H:%M:%S", std::localtime(&now));
    std::fprintf(stderr, "ttt2: deko3d: dump (F2.5o) %u at %s, frame %llu: %u targets, %zu MiB, %.1f s\n", ++dumps_done_, when,
                 static_cast<unsigned long long>(frame_number_), files, total >> 20,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stderr);
}

// ----------------------------------------------------------------- draws

void DkRenderer::draw(const Registers& regs, const Draw& d) {
    const host::nx::RcScope rc_scope_(host::nx::kRcDraw); // S2-V
    NX_STAT(++draws_);
#ifndef TTT2_NX_NO_COUNTERS
    const auto t_draw = std::chrono::steady_clock::now();
#endif
    const auto r = [&](uint32_t address) { return regs[address]; };
    if (mem2_ == nullptr || mem1_ == nullptr) return;
    const uint32_t instances = std::max<uint32_t>(d.num_instances, 1);

    DkPrimitive prim;
    bool list = false; // (restart applies to strips, fans and loops only)
    switch (r(reg::VGT_PRIMITIVE_TYPE)) {
    case 0x01: prim = DkPrimitive_Points; list = true; break;
    case 0x02: prim = DkPrimitive_Lines; list = true; break;
    case 0x03: prim = DkPrimitive_LineStrip; break;
    case 0x12: prim = DkPrimitive_LineLoop; break;
    case 0x04: prim = DkPrimitive_Triangles; list = true; break;
    case 0x05: case 0x15: prim = DkPrimitive_TriangleFan; break;
    case 0x06: prim = DkPrimitive_TriangleStrip; break;
    case 0x13: prim = DkPrimitive_Quads; list = true; break;
    case 0x14: prim = DkPrimitive_QuadStrip; break;
    default:
        report_once("unsupported primitive type", r(reg::VGT_PRIMITIVE_TYPE));
        NX_STAT(++skipped_other_);
        return;
    }
    if (d.use_opaque) {
        report_once("unsupported stream-out draw", 0);
        NX_STAT(++skipped_other_);
        return;
    }
    if (d.count == 0) return;
    const bool indexed = d.source != Draw::kAuto;
    const bool restart = indexed && (r(reg::VGT_MULTI_PRIM_IB_RESET_EN) & 1);
    const bool restart_enabled = restart && !list;

    // Render targets.
    const Target* colors[8] = {};
    uint32_t color_count = 0;
    const uint32_t target_mask = r(reg::CB_TARGET_MASK);
    for (uint32_t t = 0; t < 8; ++t) {
        if (((target_mask >> (4 * t)) & 0xF) == 0) continue;
        const uint32_t info = r(reg::CB_COLOR0_INFO + t * 4), base = r(reg::CB_COLOR0_BASE + t * 4);
        if (((info >> 2) & 0x3F) == 0 || base == 0) continue;
        colors[t] = color_target(base, r(reg::CB_COLOR0_SIZE + t * 4), info);
        if (colors[t]) color_count = t + 1;
    }
    for (uint32_t t = 0; t < color_count; ++t) {
        if (colors[t] == nullptr) {
            report_once("draw skipped: a gap among its render targets", t);
            NX_STAT(++skipped_other_);
            return;
        }
    }
    const uint32_t depth_control = r(reg::DB_DEPTH_CONTROL);
    const Target* depth = nullptr;
    if ((depth_control & 7) != 0 && (r(reg::DB_DEPTH_INFO) & 7) != 0 && r(reg::DB_DEPTH_BASE) != 0) {
        depth = depth_target(r(reg::DB_DEPTH_BASE), r(reg::DB_DEPTH_SIZE), r(reg::DB_DEPTH_INFO));
    }
    const bool rasterizer_discard = (r(reg::PA_CL_CLIP_CNTL) >> 22) & 1;
    const bool stream_out = r(reg::VGT_STRMOUT_EN) & 1;
    if (stream_out && skip_stream_out_) {
        NX_STAT(++skipped_other_);
        return;
    }
    if (color_count == 0 && depth == nullptr && !stream_out) return;
    // G159 (C5): no colour, depth only tested (no depth write, no stencil), or rasterizer discard, and no stream-out.
    if (!stream_out && (rasterizer_discard || (color_count == 0 && (depth_control & 5) == 0))) {
        NX_STAT(++inert_draws_);
        if (skip_inert_) {
            // As the skipped shadow draws (P8a): the bound depth stays "used", so it is not reloaded from memory.
            if (depth != nullptr) const_cast<Target*>(depth)->used_frame = frame_number_;
            for (uint32_t t = 0; t < color_count; ++t) const_cast<Target*>(colors[t])->used_frame = frame_number_;
            NX_STAT(++inert_skipped_);
            return;
        }
    }

    // P8a/S3-M: optional shadow map (0xF4A1F000) and VSM blur (0xF439E000) cut/half-rate.
    // TTT2 switches shadows from 1024x1024 to 512x512 during tag combos (3+ fighters) and permanently
    // on heavy stages like Riverside Promenade. Restrict strictly to MEM1 [0xF4000000, 0xF6000000) so
    // MEM2 1024x1024 character texture baking targets (e.g. 0x28F6B800) are never skipped.
    if (shadow_mode_ != 0 && !stream_out) {
        const bool is_shadow_depth = (color_count == 0 && is_mem1_shadow_dim(depth));
        const bool is_shadow_blur = (color_count == 1 && depth == nullptr && is_mem1_shadow_dim(colors[0]));
        const bool half_skip = is_shadow_blur ? (colors[0] == shadow_blur_target_ && can_skip_half_shadow(colors[0]->pitch))
                                              : (is_shadow_depth && can_skip_half_shadow(depth->pitch));
        if ((is_shadow_depth || is_shadow_blur) && (shadow_mode_ == 2 || half_skip)) {
            if (is_shadow_blur && shadow_mode_ == 2) {
                // Keep 0xF439E000 alive and cleared to white (1,1,1,1 = 100% lit / no shadow; black 0,0,0,0
                // puts the entire stage floor in shadow!). Refresh written every frame so newest_target()
                // never loses to MEM1 aliases or falls back to CPU load_texture().
                Target* sb = const_cast<Target*>(colors[0]);
                if (sb->written <= sb->overwritten || sb->shadow_clear_gen != shadow_clear_gen_) {
                    clear_new_color_target(*sb, 1.0f, 1.0f, 1.0f, 1.0f);
                    sb->shadow_clear_gen = shadow_clear_gen_;
                }
                sb->written = ++stamp_;
                sb->written_frame = frame_number_;
                sb->used_frame = frame_number_;
                note_written(sb);
            } else if (is_shadow_depth && shadow_mode_ == 2) {
                // Keep 0xF4A1F000 depth alive and cleared to 1.0 so Tag/cpu_wrote() never drops it to CPU memory.
                Target* sd = const_cast<Target*>(depth);
                if (sd->written <= sd->overwritten || sd->shadow_clear_gen != shadow_clear_gen_) {
                    clear_new_depth_target(*sd, 1.0f);
                    sd->shadow_clear_gen = shadow_clear_gen_;
                }
                sd->written = ++stamp_;
                sd->written_frame = frame_number_;
                sd->used_frame = frame_number_;
            } else if (is_shadow_blur) {
                // G184d: Half-Rate odd frame keeps the previously rendered blur. Refresh written on the color blur
                // only (protecting against cpu_wrote/aliases); never bump written on 0xF4A1F000 depth.
                Target* sb = const_cast<Target*>(colors[0]);
                if (sb->written <= sb->overwritten) NX_STAT(++shadow_half_overwritten_);
                sb->written = ++stamp_;
                sb->written_frame = frame_number_;
                sb->used_frame = frame_number_;
            } else if (is_shadow_depth) {
                const_cast<Target*>(depth)->used_frame = frame_number_;
            }
            NX_STAT(++skipped_other_);
            return;
        }
        if (is_shadow_blur && shadow_mode_ == 1) {
            shadow_blur_target_ = colors[0];
            shadow_blur_dim_ = colors[0]->pitch;
        }
    }

    // P8c: optional skip of the 864x480 additive bloom/blur post-process (0x28BC2800, 18 draws/frame).
    if (!bloom_enabled_ && !stream_out && color_count == 1 && depth == nullptr &&
        colors[0]->pitch == 864 && colors[0]->height == 480) {
        Target* b = const_cast<Target*>(colors[0]);
        if (b->written <= b->overwritten || !bloom_cleared_) {
            clear_new_color_target(*b, 0.0f, 0.0f, 0.0f, 0.0f);
            bloom_cleared_ = true;
        }
        b->written = ++stamp_;
        b->written_frame = frame_number_;
        b->used_frame = frame_number_;
        note_written(b);
        NX_STAT(++skipped_other_);
        return;
    }

    // Shaders.
    latte::ShaderEnvironment vs_env, ps_env;
    latte::build_environment(regs.value, latte::Stage::kVertex, vs_env);
    latte::build_environment(regs.value, latte::Stage::kPixel, ps_env);
    const Shader* vs = shader(latte::Stage::kVertex, r(reg::SQ_PGM_START_VS) << 8, r(reg::SQ_PGM_START_VS + 4) << 3,
                              r(reg::SQ_PGM_START_FS) << 8, r(reg::SQ_PGM_START_FS + 4) << 3, vs_env);
    const Shader* ps = shader(latte::Stage::kPixel, r(reg::SQ_PGM_START_PS) << 8, r(reg::SQ_PGM_START_PS + 4) << 3, 0, 0,
                              ps_env);
    if (vs == nullptr || ps == nullptr) {
        NX_STAT(++skipped_shader_);
        return;
    }
    if (shadow_mode_ == 3 && !stream_out && color_count == 0 && is_mem1_shadow_dim(depth)) {
        bool is_char_mesh = false;
        for (uint32_t i = 0; i < 16; ++i) {
            if (vs->info.vb_extent[i] == 0) continue;
            const uint32_t base = kResourceBase + (resource::kVsAttrib + i) * resource::kWords * 4;
            if ((r(base + 24) >> 30) == (resource::kTypeValidBuffer >> 30) && is_so_buffer_addr(r(base))) {
                is_char_mesh = true;
                break;
            }
        }
        if (!is_char_mesh) {
            const_cast<Target*>(depth)->used_frame = frame_number_;
            NX_STAT(++skipped_other_);
            return;
        }
    }

    // F2.4: textures and samplers, before the draw's arena memory (uploads may use the arena and submit).
    bool draw_needs_full_barrier = uploads_pending_;
    DkResHandle vs_handles[latte::abi::kTextureSlots] = {}, ps_handles[latte::abi::kTextureSlots] = {};
    uint32_t vs_scaled_mask = 0, ps_scaled_mask = 0;
    const auto resolve_textures = [&](const Shader* s, uint32_t resource_base, uint32_t sampler_base, uint32_t border_base,
                                      DkResHandle* out, uint32_t& scaled_mask) {
        for (uint32_t mask = s->info.texture_mask & ((1u << latte::abi::kTextureSlots) - 1u); mask != 0; mask &= mask - 1) {
            const uint32_t slot = static_cast<uint32_t>(std::countr_zero(mask));
            uint32_t words[7], sampler_words[3];
            for (int i = 0; i < 7; ++i) words[i] = r(kResourceBase + ((resource_base + slot) * resource::kWords + i) * 4);
            for (int i = 0; i < 3; ++i) sampler_words[i] = r(kSamplerBase + ((sampler_base + slot) * sampler::kWords + i) * 4);
            float border[4];
            for (int i = 0; i < 4; ++i) border[i] = std::bit_cast<float>(r(border_base + slot * 16 + i * 4));
            const bool shadow = (s->info.shadow_mask >> slot) & 1;
            const uint32_t smp = sampler_index(sampler_words, border, shadow);
            const bool valid = (words[6] >> 30) == (resource::kTypeValidTexture >> 30);
            tex_current_ = nullptr;
            out[slot] = dkMakeTextureHandle(valid ? texture_handle(words) : 0, smp);
            NX_STAT(++tex_bound_);
            if (watching_ && diag_stage_ == 1 && watch_ntex_ < 4) { // build 5: TTT2_NX_SEG_WATCH
                const TexResource tr = decode_resource(words);
                const Texture* t = tex_current_;
                const Target* from = t == nullptr ? nullptr : t->last_path == kPathAlias ? t->alias : t->copied_from;
                watch_tex_[watch_ntex_++] = {tr.base, tr.width, tr.height, tr.format, from ? from->address : 0,
                                             static_cast<uint8_t>(t ? t->last_path : 0xFF)};
            }
            if (const Texture* t = tex_current_; t != nullptr) { // F2.5n: what it read
                if (lazy_barrier_ && (t->pending_copy_seq == full_barrier_seq_ ||
                                      (t->last_path == kPathAlias && t->alias != nullptr &&
                                       t->alias->pending_copy_seq == full_barrier_seq_))) {
                    draw_needs_full_barrier = true;
                }
                const Target* source = nullptr;
                if (t->last_path == kPathAlias) {
                    source = t->alias;
                    if (t->alias != nullptr && std::fabs(t->alias->scale - 1.0f) > 0.001f && !is_mem1_shadow_dim(t->alias)) {
                        scaled_mask |= 1u << slot;
                    }
                    diag_reads_ |= t->alias->depth ? kReadsDepth : kReadsColorInPlace;
                } else if (t->last_path == kPathCopy || t->last_path == kPathBlocks) {
                    source = t->copied_from;
                    diag_reads_ |= t->last_path == kPathCopy ? kReadsCopied : kReadsBlocks;
                }
                if ((diag_category_ != 0 || paint_log_pending_) && diag_slot_count_ < 16) { // (G149 a: PAINT too)
                    const TexResource tr = decode_resource(words);
                    diag_slots_[diag_slot_count_++] = {diag_stage_, static_cast<uint8_t>(slot), t->last_path, tr.base,
                                                       tr.width, tr.height, tr.format, source};
                }
            }
        }
    };
    // F2.5n: the live diagnostic. Category 4 decides before the textures resolve (the PS is known); the others after.
    diag_reads_ = 0;
    diag_slot_count_ = 0;
    diag_memory_ = diag_category_ == 4 &&
                   (diag_index_ == 0 || (diag_index_ <= diag_keys_.size() && diag_keys_[diag_index_ - 1] == ps->key));
    diag_stage_ = 0;
    draw_colors_ = colors; // build 6 (G135): TTT2_NX_FEEDBACK_COPY
    draw_ps_key_ = ps->key; // G148 a
    // G148 c: PAINT's eraser paints black (b14-2). While PAINT is open (the title reads targets with the CPU), one line
    // per new state of a draw into a 256x256 colour target: PS, blend, write mask, alpha test and its reference.
    // G149 a: and, after the textures resolve, what each texture of that draw read (paint_log_pending_).
    paint_log_pending_ = false;
    if (cpu_read_targets() != 0 && color_count != 0 && colors[0]->pitch == 256 && colors[0]->height == 256 &&
        paint_draw_keys_.size() < 60) {
        const uint32_t blend = r(reg::CB_BLEND0_CONTROL), cc = r(reg::CB_COLOR_CONTROL), mask = r(reg::CB_TARGET_MASK);
        const uint32_t at = r(reg::SX_ALPHA_TEST_CONTROL), aref = r(reg::SX_ALPHA_REF);
        const uint64_t k = ps->key ^ (uint64_t{blend} * 0x9E3779B97F4A7C15ull) ^ (uint64_t{cc} << 7) ^
                           (uint64_t{mask} << 23) ^ (uint64_t{at} << 41) ^ uint64_t{colors[0]->address};
        if (std::find(paint_draw_keys_.begin(), paint_draw_keys_.end(), k) == paint_draw_keys_.end()) {
            paint_draw_keys_.push_back(k);
            std::fprintf(stderr,
                         "ttt2: deko3d: PAINT draw (G148 c): target 0x%08X fmt 0x%03X, ps %016llX, blend 0x%08X, colour "
                         "control 0x%08X, mask 0x%08X, alpha test 0x%08X ref %g, %u colour target(s), frame %llu\n",
                         colors[0]->address, colors[0]->format, static_cast<unsigned long long>(ps->key), blend, cc, mask,
                         at, std::bit_cast<float>(aref), color_count, static_cast<unsigned long long>(frame_number_));
            paint_log_pending_ = true;
        }
    }
    draw_color_count_ = color_count;
    if (seg_watch_ != 0) { // build 5 (G134)
        const Target* first = color_count ? colors[0] : depth;
        watching_ = first != nullptr && first->address == seg_watch_;
        watch_ntex_ = 0;
    }
    std::optional<host::nx::RcScope> rc_resolve_;
    rc_resolve_.emplace(host::nx::kRcTexResolve); // S2-V
    resolve_textures(vs, resource::kVsTexture, sampler::kVs, reg::TD_VS_SAMPLER_BORDER0_RED, vs_handles, vs_scaled_mask);
    diag_stage_ = 1;
    resolve_textures(ps, resource::kPsTexture, sampler::kPs, reg::TD_PS_SAMPLER_BORDER0_RED, ps_handles, ps_scaled_mask);
    rc_resolve_.reset();
    draw_colors_ = nullptr; // (build 6: only while this draw's textures resolve)
    if (paint_log_pending_) { // G149 a
        paint_log_pending_ = false;
        const uint32_t saved = diag_category_;
        if (saved == 0) diag_category_ = 99; // (prefix only: "category 99" = PAINT)
        diag_log_draw(0, regs, vs->key, ps->key, diag_reads_, ((r(reg::CB_COLOR_CONTROL) >> 8) & 1) != 0,
                      color_count ? colors[0] : nullptr, depth);
        diag_category_ = saved;
        if (saved == 0) diag_slot_count_ = 0;
    }
    if (diag_category_ != 0) {
        uint32_t blend_bits = (r(reg::CB_COLOR_CONTROL) >> 8) & 0xFF & ((1u << color_count) - 1);
        for (uint32_t i = 0; i < color_count; ++i) {
            if (colors[i]->integer) blend_bits &= ~(1u << i);
        }
        const uint32_t reads = diag_reads_;
        diag_memory_ = false;
        if (diag_in(reads, blend_bits != 0)) {
            ++diag_in_category_;
            const auto at = std::find(diag_keys_.begin(), diag_keys_.end(), ps->key);
            size_t index = static_cast<size_t>(at - diag_keys_.begin());
            if (at == diag_keys_.end() && diag_keys_.size() < host::nx::kDiagMaxIndex) {
                diag_keys_.push_back(ps->key);
                diag_key_draws_.push_back(0);
                diag_log_draw(static_cast<uint32_t>(index + 1), regs, vs->key, ps->key, reads, blend_bits != 0,
                              color_count ? colors[0] : nullptr, depth);
            }
            if (index < diag_key_draws_.size()) ++diag_key_draws_[index];
            const bool selected = diag_index_ == 0 || index + 1 == diag_index_ ||
                                  (diag_group_ && index + 1 > diag_index_ && index + 1 < diag_index_ + 10); // G153
            if (selected && diag_category_ == 4) {
                ++diag_memory_draws_;
            } else if (selected) {
                ++diag_skipped_;
                if (diag_category_ == 8) host::nx::debug_state().skip_ps_draws.fetch_add(1, std::memory_order_relaxed); // G153
                return;
            }
        }
    }

    // Per-draw constants (gpu/vulkan/draw.cpp, with the deko meaning of a Buffer).
    // P8b: only populate banks, buffers, and vertex buffers the bound VS/PS actually reference.
    latte::abi::DrawConstants dc{};
    const auto resource_buffer = [&](uint32_t slot) {
        const uint32_t base = kResourceBase + slot * resource::kWords * 4;
        if ((r(base + 24) >> 30) != (resource::kTypeValidBuffer >> 30)) return latte::abi::Buffer{};
        return buffer_descriptor(r(base), r(base + 4) + 1, (r(base + 8) >> 8) & 0x7FF);
    };
    const uint32_t vs_cb_mask = (vs->info.constant_bank_mask | (gpu_check_ ? 1u : 0u)) & 0xFFFFu;
    for (uint32_t m = vs_cb_mask; m != 0; m &= m - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(m));
        if (const uint32_t a = r(reg::SQ_ALU_CONST_CACHE_VS_0 + i * 4)) {
            dc.vs_cb[i] = buffer_descriptor(a << 8, r(reg::SQ_ALU_CONST_BUFFER_SIZE_VS_0 + i * 4) << 8, 16);
        }
    }
    const uint32_t ps_cb_mask = ps->info.constant_bank_mask & 0xFFFFu;
    for (uint32_t m = ps_cb_mask; m != 0; m &= m - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(m));
        if (const uint32_t a = r(reg::SQ_ALU_CONST_CACHE_PS_0 + i * 4)) {
            dc.ps_cb[i] = buffer_descriptor(a << 8, r(reg::SQ_ALU_CONST_BUFFER_SIZE_PS_0 + i * 4) << 8, 16);
        }
    }
    for (uint32_t m = vs->info.buffer_mask & 0xFFFFu; m != 0; m &= m - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(m));
        dc.vs_buf[i] = resource_buffer(resource::kVsBuffer + i);
    }
    for (uint32_t m = ps->info.buffer_mask & 0xFFFFu; m != 0; m &= m - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(m));
        dc.ps_buf[i] = resource_buffer(resource::kPsBuffer + i);
    }
    for (uint32_t i = 0; i < 16; ++i) {
        if (vs->info.vb_extent[i] != 0 || (gpu_check_ && i == 0)) {
            dc.vb[i] = resource_buffer(resource::kVsAttrib + i);
        }
    }
    if (stream_out) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t base = r(reg::VGT_STRMOUT_BUFFER_BASE_0 + i * 16) << 8;
            const uint32_t offset = r(reg::VGT_STRMOUT_BUFFER_OFFSET_0 + i * 16) * 4;
            const uint32_t size = r(reg::VGT_STRMOUT_BUFFER_SIZE_0 + i * 16) * 4;
            if (base == 0 || size <= offset) continue;
            dc.so[i] = buffer_descriptor(base + offset, size - offset, 0);
            so_ranges_curr_.push_back({base + offset, base + size});
        }
    }
    dc.base_vertex = r(reg::SQ_VTX_BASE_VTX_LOC);
    dc.start_instance = r(reg::SQ_VTX_START_INST_LOC);
    dc.step_rate[0] = r(reg::VGT_INSTANCE_STEP_RATE_0);
    dc.step_rate[1] = r(reg::VGT_INSTANCE_STEP_RATE_0 + 4);
    dc.alpha_ref = std::bit_cast<float>(r(reg::SX_ALPHA_REF));
    dc.pad = alpha_test8_ ? 1u : 0u; // G153 f: alpha_test8() in the PS (dc.scaled.w bit 0)
    const float pass_scale = color_count ? colors[0]->scale : (depth ? depth->scale : 1.0f);
    dc.point_size = static_cast<float>((r(reg::PA_SU_POINT_SIZE) >> 16) & 0xFFFF) / 8.0f * pass_scale;
    dc.pixel_scale = pass_scale;
    dc.texture_scale = res_scale_;
    dc.vs_scaled_textures = vs_scaled_mask;
    dc.ps_scaled_textures = ps_scaled_mask;
    if (gpu_check_) {
        if (dc.vb[0].size) check_ranges_[0] = dc.vb[0];
        if (dc.vs_cb[0].size) check_ranges_[1] = dc.vs_cb[0];
    }

    // P8b: resolve guest index buffer (static cache + 16-bit fast path when safe, else arena).
    DkGpuAddr dc_gpu = 0, regs_gpu[2] = {}, index_gpu = 0;
    const uint32_t regs_size[2] = {vs->info.uses_registers ? 4096u : 0u, ps->info.uses_registers ? 4096u : 0u};
    bool idx_use_u16 = false;
    uint32_t idx_type = 0, idx_swap = 0, idx_marker = 0xFFFFFFFFu;
    bool idx_wide = false;
    const uint8_t* idx_source = nullptr;
    uint32_t index_bytes_arena = 0;
    std::optional<host::nx::RcScope> rc_indices_;
    if (indexed) rc_indices_.emplace(host::nx::kRcIndices); // S2-V
    if (indexed) {
        idx_type = r(reg::VGT_DMA_INDEX_TYPE);
        idx_wide = (idx_type & 1) != 0;
        idx_swap = (idx_type >> 2) & 3;
        const uint32_t restart_index = r(reg::VGT_MULTI_PRIM_IB_RESET_INDX);
        idx_marker = restart ? restart_index : 0xFFFFFFFFu;
        idx_use_u16 = !idx_wide && (!restart || restart_index == 0xFFFFu);
        const uint32_t guest_idx_bytes = d.count * (idx_wide ? 4u : 2u);
        const uint32_t out_idx_bytes = d.count * (idx_use_u16 ? 2u : 4u);
        idx_source = d.host_indices;
        if (idx_source == nullptr) {
            if (!guest_memory_committed(d.index_address, guest_idx_bytes)) {
                report_once("draw skipped: index buffer outside guest memory, at", d.index_address);
                NX_STAT(++skipped_other_);
                return;
            }
            idx_source = guest_pointer(d.index_address);
        }
        bool cached = false;
        if (d.host_indices == nullptr && idx_cache_mem_ != nullptr && out_idx_bytes <= (1u << 20)) {
            const IdxKey key{d.index_address, d.count, idx_type, idx_marker};
            auto it = idx_cache_.find(key);
            if (it != idx_cache_.end() && !it->second.dynamic) {
                CachedIdx& e = it->second;
                if (!e.dirty) {
                    index_gpu = e.gpu;
                    cached = true;
                    NX_STAT(++idx_hits_);
                } else {
                    const uint64_t h = hash_bytes(idx_source, guest_idx_bytes);
                    if (h == e.hash) {
                        e.dirty = false;
                        index_gpu = e.gpu;
                        cached = true;
                        NX_STAT(++idx_hits_);
                    } else if (++e.rebuilds >= 2) {
                        e.dynamic = true;
                        NX_STAT(++idx_dynamic_);
                    } else {
                        const uint32_t off = (idx_cache_used_ + 15u) & ~15u;
                        if (off + out_idx_bytes <= kIdxCacheBytes) {
                            auto* dst = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(idx_cache_mem_)) + off;
                            convert_indices(dst, idx_source, d.count, false, idx_wide, idx_swap, restart, idx_marker,
                                            idx_use_u16);
                            armDCacheFlush(dst, out_idx_bytes);
                            idx_cache_uploaded_ = true;
                            e.gpu = dkMemBlockGetGpuAddr(idx_cache_mem_) + off;
                            e.hash = h;
                            e.dirty = false;
                            e.u16 = idx_use_u16;
                            idx_cache_used_ = off + out_idx_bytes;
                            if (idx_cache_used_ > kIdxCacheBytes - (1u << 20)) idx_cache_reset_needed_ = true;
                            index_gpu = e.gpu;
                            cached = true;
                            NX_STAT(++idx_misses_);
                        } else {
                            idx_cache_reset_needed_ = true;
                        }
                    }
                }
            } else if (it == idx_cache_.end()) {
                const uint32_t off = (idx_cache_used_ + 15u) & ~15u;
                if (off + out_idx_bytes <= kIdxCacheBytes) {
                    auto* dst = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(idx_cache_mem_)) + off;
                    convert_indices(dst, idx_source, d.count, false, idx_wide, idx_swap, restart, idx_marker,
                                    idx_use_u16);
                    armDCacheFlush(dst, out_idx_bytes);
                    idx_cache_uploaded_ = true;
                    CachedIdx e{};
                    e.gpu = dkMemBlockGetGpuAddr(idx_cache_mem_) + off;
                    e.address = d.index_address;
                    e.guest_bytes = guest_idx_bytes;
                    e.hash = hash_bytes(idx_source, guest_idx_bytes);
                    e.u16 = idx_use_u16;
                    auto [ins, _] = idx_cache_.emplace(key, e);
                    CachedIdx* ep = &ins->second;
                    for_pages(d.index_address, uint64_t{d.index_address} + guest_idx_bytes,
                              [&](uint32_t page) { idx_pages_[page].push_back(ep); });
                    idx_cache_used_ = off + out_idx_bytes;
                    if (idx_cache_used_ > kIdxCacheBytes - (1u << 20)) idx_cache_reset_needed_ = true;
                    index_gpu = ep->gpu;
                    cached = true;
                    NX_STAT(++idx_misses_);
                } else {
                    idx_cache_reset_needed_ = true;
                }
            } else {
                NX_STAT(++idx_dynamic_);
            }
        }
        if (!cached) index_bytes_arena = out_idx_bytes;
    }

    rc_indices_.reset();
    // Memory of this draw in the slot's arena, before anything is recorded (allocating may submit).
    uint32_t total = ((sizeof dc + 255) & ~255u) + regs_size[0] + regs_size[1] + index_bytes_arena + 3 * 256;
    if (total > kArenaSize) {
        report_once("draw skipped: too big for the arena", d.count);
        NX_STAT(++skipped_other_);
        return;
    }
    {
        // One allocation, carved up (so that a submission cannot fall between the parts).
        DkGpuAddr gpu = 0;
        uint8_t* p = arena(total, DK_UNIFORM_BUF_ALIGNMENT, gpu);
        const auto carve = [&](uint32_t size, DkGpuAddr& out) {
            uint8_t* at = p;
            out = gpu;
            const uint32_t step = (size + 255) & ~255u;
            p += step;
            gpu += step;
            return at;
        };
        std::memcpy(carve(sizeof dc, dc_gpu), &dc, sizeof dc);
        if (regs_size[0]) std::memcpy(carve(4096, regs_gpu[0]), &regs.value[reg::SQ_ALU_CONSTANT0_256 >> 2], 4096);
        if (regs_size[1]) std::memcpy(carve(4096, regs_gpu[1]), &regs.value[reg::SQ_ALU_CONSTANT0_0 >> 2], 4096);
        if (index_bytes_arena != 0) {
            convert_indices(carve(index_bytes_arena, index_gpu), idx_source, d.count, d.source == Draw::kImmediate,
                            idx_wide, idx_swap, restart, idx_marker, idx_use_u16);
        }
    }
    if (lazy_barrier_ && !draw_needs_full_barrier) {
        for (uint32_t i = 0; i < color_count; ++i) {
            if (colors[i]->pending_copy_seq == full_barrier_seq_) draw_needs_full_barrier = true;
        }
        if (depth != nullptr && depth->pending_copy_seq == full_barrier_seq_) draw_needs_full_barrier = true;
    }
    DkCmdBuf c = cmd();
    // F2.4: copies into textures done, new descriptors seen and what was rendered and is now sampled written out.
    if (draw_needs_full_barrier || descriptors_written_ || image_barrier_needed_ || idx_cache_uploaded_) {
        const DkBarrier mode = draw_needs_full_barrier ? DkBarrier_Full : image_barrier_needed_ ? DkBarrier_Fragments : DkBarrier_None;
        uint32_t flags = descriptors_written_ ? DkInvalidateFlags_Descriptors : 0;
        if (draw_needs_full_barrier || image_barrier_needed_) flags |= DkInvalidateFlags_Image;
        if (idx_cache_uploaded_) flags |= DkInvalidateFlags_L2Cache;
        nx_barrier(c, mode, flags);
        if (image_barrier_needed_ || draw_needs_full_barrier) image_barrier_at_ = stamp_;
        if (draw_needs_full_barrier) uploads_pending_ = false;
        descriptors_written_ = image_barrier_needed_ = idx_cache_uploaded_ = false;
        NX_STAT(++tex_barriers_);
    }
    if (invalidate_ && code_loaded_) { // F2.3e: shader code loaded since the last invalidation
        nx_barrier(c, DkBarrier_None, DkInvalidateFlags_Shader);
        code_loaded_ = false;
        NX_STAT(++invalidations_);
    }

    // Stream-out written by earlier draws (skinned vertices) finished before this one reads it.
    if (stream_out_pending_ && !stream_out) {
        nx_barrier(c, DkBarrier_Primitives, DkInvalidateFlags_L2Cache | DkInvalidateFlags_Shader);
        stream_out_pending_ = false;
    }

    // Targets.
    DkImageView views[8], depth_view;
    const DkImageView* color_views[8];
    uint32_t pass_width = UINT32_MAX, pass_height = UINT32_MAX;
    for (uint32_t i = 0; i < color_count; ++i) {
        dkImageViewDefaults(&views[i], &colors[i]->image);
        color_views[i] = &views[i];
        pass_width = std::min(pass_width, colors[i]->pitch);
        pass_height = std::min(pass_height, colors[i]->height);
    }
    if (depth) {
        dkImageViewDefaults(&depth_view, &depth->image);
        pass_width = std::min(pass_width, depth->pitch);
        pass_height = std::min(pass_height, depth->height);
    }
    if (pass_width == UINT32_MAX) pass_width = pass_height = 1;
    if (timing_) { // F2.3i: a new segment when the targets change
        const Target* first = color_count ? colors[0] : depth;
        const uint64_t label = (uint64_t{first ? first->address : 0} << 32) | (uint64_t{pass_width & 0x3FFF} << 18) |
                               (uint64_t{pass_height & 0x3FFF} << 4) | (uint64_t{color_count} << 1) | (depth ? 1 : 0);
        if (label != timing_label_ || timing_level_ >= 2) {
            timing_mark(c, label, color_count ? static_cast<uint32_t>(colors[0]->f.format) : 0,
                        depth ? static_cast<uint32_t>(depth->f.format) : 0, vs, ps);
        }
        ++slots_[slot_].marks.back().draws;
        if (watching_) { // build 5 (G134): TTT2_NX_SEG_WATCH
            Slot& ws = slots_[slot_];
            if (ws.watch.size() < 160) {
                WatchDraw w{};
                w.vs = vs->key;
                w.ps = ps->key;
                w.count = d.count;
                w.instances = instances;
                w.prim = r(reg::VGT_PRIMITIVE_TYPE);
                w.depth_control = r(reg::DB_DEPTH_CONTROL);
                w.blend = (r(reg::CB_COLOR_CONTROL) >> 8) & 0xFF;
                w.ntex = watch_ntex_;
                for (uint32_t i = 0; i < watch_ntex_; ++i) {
                    w.tex[i] = watch_tex_[i].base;
                    w.tex_size[i] = watch_tex_[i].width << 16 | watch_tex_[i].height;
                    w.tex_format[i] = watch_tex_[i].format;
                    w.tex_source[i] = watch_tex_[i].source;
                    w.tex_path[i] = watch_tex_[i].path;
                }
                ws.watch.push_back(w);
            } else {
                ++ws.watch_more;
            }
        }
    }
    const bool use_cache = state_cache_;
    bool rt_changed = !use_cache || !state_.rt_valid || color_count != state_.color_count || depth != state_.depth;
    if (!rt_changed) {
        for (uint32_t i = 0; i < color_count; ++i) {
            if (colors[i] != state_.colors[i]) { rt_changed = true; break; }
        }
    }
    if (rt_changed) {
        dkCmdBufBindRenderTargets(c, color_views, color_count, depth ? &depth_view : nullptr);
        state_.rt_valid = true;
        state_.color_count = color_count;
        for (uint32_t i = 0; i < color_count; ++i) state_.colors[i] = colors[i];
        state_.depth = depth;
    }

    // Shaders, constants, guest memory, textures.
    const DkShader* stages[2] = {&vs->shader, &ps->shader};
    if (diag_category_ == 7 && diag_index_ != 0) {
        if (const DkShader* v = variant(*ps, diag_index_)) stages[1] = v, ++variant_draws_;
    }
    if (!use_cache || stages[0] != state_.vs || stages[1] != state_.ps) {
        dkCmdBufBindShaders(c, DkStageFlag_GraphicsMask, stages, 2);
        state_.vs = stages[0];
        state_.ps = stages[1];
    }
    const DkBufExtents dcx = {dc_gpu, static_cast<uint32_t>(sizeof dc)};
    dkCmdBufBindUniformBuffers(c, DkStage_Vertex, deko_abi::kDrawConstantsBinding, &dcx, 1);
    dkCmdBufBindUniformBuffers(c, DkStage_Fragment, deko_abi::kDrawConstantsBinding, &dcx, 1);
    if (regs_size[0]) {
        const DkBufExtents x = {regs_gpu[0], 4096};
        dkCmdBufBindUniformBuffers(c, DkStage_Vertex, deko_abi::kRegistersBinding, &x, 1);
    }
    if (regs_size[1]) {
        const DkBufExtents x = {regs_gpu[1], 4096};
        dkCmdBufBindUniformBuffers(c, DkStage_Fragment, deko_abi::kRegistersBinding, &x, 1);
    }
    const DkGpuAddr m2 = dkMemBlockGetGpuAddr(mem2_), m1 = dkMemBlockGetGpuAddr(mem1_);
    if (!use_cache || !state_.guest_ssbo_bound) {
        const uint32_t m2_size = layout::kMem2End - layout::kMem2Base, m1_size = layout::kMem1Size;
        const DkBufExtents guest[6] = {{m2, m2_size}, {m2, m2_size}, {m1, m1_size}, {m1, m1_size}, {m2, m2_size}, {m1, m1_size}};
        dkCmdBufBindStorageBuffers(c, DkStage_Vertex, 0, guest, 6);
        dkCmdBufBindStorageBuffers(c, DkStage_Fragment, 0, guest, 6);
        dkCmdBufBindVtxAttribState(c, nullptr, 0);
        dkCmdBufBindVtxBufferState(c, nullptr, 0);
        state_.guest_ssbo_bound = true;
    }
    const auto bind_textures = [&](const Shader* s, DkStage stage, const DkResHandle* handles,
                                   DkResHandle* cached, uint32_t& valid_mask) {
        for (uint32_t mask = s->info.texture_mask & ((1u << latte::abi::kTextureSlots) - 1u); mask != 0; mask &= mask - 1) {
            const uint32_t slot = static_cast<uint32_t>(std::countr_zero(mask));
            const uint32_t bit = 1u << slot;
            if (use_cache && (valid_mask & bit) && cached[slot] == handles[slot]) continue;
            dkCmdBufBindTexture(c, stage, deko_abi::kTextureBinding + slot, handles[slot]);
            cached[slot] = handles[slot];
            valid_mask |= bit;
        }
    };
    bind_textures(vs, DkStage_Vertex, vs_handles, state_.vs_tex, state_.vs_tex_valid);
    bind_textures(ps, DkStage_Fragment, ps_handles, state_.ps_tex, state_.ps_tex_valid);
    // F2.5b: the banks the shaders read as uniform buffers, over the blocks' guest memory (256-byte aligned, as
    // GX2 places them); a bank with no block reads zeros.
    RingEntry* ring_draw = nullptr;
    const auto bind_banks = [&](const Shader* s, DkStage stage, const latte::abi::Buffer* cb,
                                DkBufExtents* cached, uint32_t& valid_mask) {
        for (uint32_t banks = s->ubo_banks; banks != 0; banks &= banks - 1) {
            const uint32_t bank = static_cast<uint32_t>(std::countr_zero(banks));
            const latte::abi::Buffer& b = cb[bank];
            DkBufExtents x = {dkMemBlockGetGpuAddr(zeros_), DK_MEMBLOCK_ALIGNMENT};
            if (b.size != 0 && (b.address_lo & 0xFF) == 0) {
                x.addr = (b.address_hi == deko_abi::kRegionMem2 ? m2 : m1) + b.address_lo;
                x.size = std::min<uint32_t>((b.size + 15) & ~15u, DK_UNIFORM_BUF_MAX_SIZE);
            } else if (b.size != 0) {
                report_once("uniform block not 256-byte aligned (reads zeros)", b.address_lo);
            }
            const uint32_t bit = 1u << bank;
            if (!use_cache || !(valid_mask & bit) || cached[bank].addr != x.addr || cached[bank].size != x.size) {
                dkCmdBufBindUniformBuffers(c, stage, deko_abi::kConstantBankBinding + bank, &x, 1);
                cached[bank] = x;
                valid_mask |= bit;
            }
            if (bank < 8) {
                ring_draw->bank_addr[stage == DkStage_Fragment][bank] = x.addr;
                ring_draw->bank_size[stage == DkStage_Fragment][bank] = x.size;
            }
        }
    };
    ring_draw = &ring_push();
    ring_draw->vs = vs->key;
    ring_draw->ps = ps->key;
    ring_draw->target = color_count ? colors[0]->address : depth ? depth->address : 0;
    ring_draw->count = d.count;
    ring_draw->banks[0][0] = vs->ubo_banks;
    ring_draw->banks[1][0] = ps->ubo_banks;
    bind_banks(vs, DkStage_Vertex, dc.vs_cb, state_.vs_ubo, state_.vs_ubo_valid);
    bind_banks(ps, DkStage_Fragment, dc.ps_cb, state_.ps_ubo, state_.ps_ubo_valid);

    // Fixed-function state from the registers.
    const uint32_t mode = r(reg::PA_SU_SC_MODE_CNTL);
    DkRasterizerState rs{};
    dkRasterizerStateDefaults(&rs);
    rs.rasterizerEnable = rasterizer_discard ? 0 : 1;
    rs.cullMode = static_cast<DkFace>(mode & 3); // bit 0 front, bit 1 back
    const bool cw = ((mode >> 2) & 1) != flip_face_; // FACE: 1 clockwise front
    rs.frontFace = cw ? DkFrontFace_CW : DkFrontFace_CCW;
    const uint32_t polygon = ((mode >> 3) & 3) ? (mode >> 5) & 7 : 2;
    rs.polygonModeFront = rs.polygonModeBack = static_cast<DkPolygonMode>(std::min<uint32_t>(polygon, 2));
    rs.depthClampEnable = ((r(reg::PA_CL_CLIP_CNTL) >> 26) & 3) == 3;
    const bool offset_enable = (mode >> 11) & 1;
    rs.depthBiasEnableMask = offset_enable ? DkPolygonFlag_All : 0;
    if (!use_cache || !state_.has_rs || std::memcmp(&rs, &state_.rs, sizeof rs) != 0) {
        dkCmdBufBindRasterizerState(c, &rs);
        state_.rs = rs;
        state_.has_rs = true;
    }
    if (offset_enable) {
        dkCmdBufSetDepthBias(c, std::bit_cast<float>(r(reg::PA_SU_POLY_OFFSET_FRONT_SCALE + 4)),
                             std::bit_cast<float>(r(reg::PA_SU_POLY_OFFSET_CLAMP)),
                             std::bit_cast<float>(r(reg::PA_SU_POLY_OFFSET_FRONT_SCALE)) / 16.0f);
    }

    const uint32_t color_control = r(reg::CB_COLOR_CONTROL);
    const uint32_t blend_enable = (color_control >> 8) & 0xFF;
    const bool per_mrt = (color_control >> 7) & 1;
    DkColorState cs{};
    dkColorStateDefaults(&cs);
    DkColorWriteState cws{};
    dkColorWriteStateDefaults(&cws);
    DkBlendState blends[8]{};
    uint32_t blend_mask = 0;
    for (uint32_t i = 0; i < color_count; ++i) {
        dkColorWriteStateSetMask(&cws, i, (target_mask >> (4 * i)) & 0xF);
        dkBlendStateDefaults(&blends[i]);
        if (!((blend_enable >> i) & 1) || colors[i]->integer) continue;
        blend_mask |= 1u << i;
        const uint32_t b = r(reg::CB_BLEND0_CONTROL + (per_mrt ? i * 4 : 0));
        blends[i].srcColorBlendFactor = blend_factor(b & 0x1F);
        blends[i].colorBlendOp = blend_op((b >> 5) & 7);
        blends[i].dstColorBlendFactor = blend_factor((b >> 8) & 0x1F);
        if ((b >> 29) & 1) {
            blends[i].srcAlphaBlendFactor = blend_factor((b >> 16) & 0x1F);
            blends[i].alphaBlendOp = blend_op((b >> 21) & 7);
            blends[i].dstAlphaBlendFactor = blend_factor((b >> 24) & 0x1F);
        } else {
            blends[i].srcAlphaBlendFactor = blends[i].srcColorBlendFactor;
            blends[i].alphaBlendOp = blends[i].colorBlendOp;
            blends[i].dstAlphaBlendFactor = blends[i].dstColorBlendFactor;
        }
    }
    cs.blendEnableMask = blend_mask;
    if (!use_cache || !state_.has_cs || std::memcmp(&cs, &state_.cs, sizeof cs) != 0) {
        dkCmdBufBindColorState(c, &cs);
        state_.cs = cs;
        state_.has_cs = true;
    }
    if (!use_cache || !state_.has_cws || std::memcmp(&cws, &state_.cws, sizeof cws) != 0) {
        dkCmdBufBindColorWriteState(c, &cws);
        state_.cws = cws;
        state_.has_cws = true;
    }
    if (color_count && (!use_cache || color_count != state_.blend_count ||
                        std::memcmp(blends, state_.blends, color_count * sizeof(DkBlendState)) != 0)) {
        dkCmdBufBindBlendStates(c, 0, blends, color_count);
        std::memcpy(state_.blends, blends, color_count * sizeof(DkBlendState));
        state_.blend_count = color_count;
    }
    const float bc[4] = {std::bit_cast<float>(r(reg::CB_BLEND_RED)), std::bit_cast<float>(r(reg::CB_BLEND_RED + 4)),
                         std::bit_cast<float>(r(reg::CB_BLEND_RED + 8)), std::bit_cast<float>(r(reg::CB_BLEND_RED + 12))};
    if (!use_cache || !state_.has_blend_const || std::memcmp(bc, state_.blend_const, sizeof bc) != 0) {
        dkCmdBufSetBlendConst(c, bc[0], bc[1], bc[2], bc[3]);
        std::memcpy(state_.blend_const, bc, sizeof bc);
        state_.has_blend_const = true;
    }

    DkDepthStencilState ds{};
    dkDepthStencilStateDefaults(&ds);
    ds.depthTestEnable = depth && ((depth_control >> 1) & 1);
    ds.depthWriteEnable = depth && ((depth_control >> 2) & 1);
    ds.depthCompareOp = compare_op(depth_control >> 4);
    if (depth_noop_ && ds.depthTestEnable && !ds.depthWriteEnable && ds.depthCompareOp == DkCompareOp_Always) {
        ds.depthTestEnable = false; // G157
        NX_STAT(++depth_noop_draws_);
    }
    const bool stencil = depth && depth->f.stencil && (depth_control & 1);
    ds.stencilTestEnable = stencil;
    const bool backface = (depth_control >> 7) & 1;
    ds.stencilFrontFailOp = stencil_op(depth_control >> 11);
    ds.stencilFrontPassOp = stencil_op(depth_control >> 14);
    ds.stencilFrontDepthFailOp = stencil_op(depth_control >> 17);
    ds.stencilFrontCompareOp = compare_op(depth_control >> 8);
    ds.stencilBackFailOp = stencil_op(depth_control >> (backface ? 23 : 11));
    ds.stencilBackPassOp = stencil_op(depth_control >> (backface ? 26 : 14));
    ds.stencilBackDepthFailOp = stencil_op(depth_control >> (backface ? 29 : 17));
    ds.stencilBackCompareOp = compare_op(depth_control >> (backface ? 20 : 8));
    if (!use_cache || !state_.has_ds || std::memcmp(&ds, &state_.ds, sizeof ds) != 0) {
        dkCmdBufBindDepthStencilState(c, &ds);
        state_.ds = ds;
        state_.has_ds = true;
    }
    if (stencil) {
        const uint32_t ref = r(reg::DB_STENCILREFMASK), ref_bf = backface ? r(reg::DB_STENCILREFMASK_BF) : ref;
        if (!use_cache || !state_.has_stencil || ref != state_.stencil_front || ref_bf != state_.stencil_back) {
            dkCmdBufSetStencil(c, DkFace_Front, (ref >> 16) & 0xFF, ref & 0xFF, (ref >> 8) & 0xFF);
            dkCmdBufSetStencil(c, DkFace_Back, (ref_bf >> 16) & 0xFF, ref_bf & 0xFF, (ref_bf >> 8) & 0xFF);
            state_.stencil_front = ref;
            state_.stencil_back = ref_bf;
            state_.has_stencil = true;
        }
    }

    // Viewport: the Latte transform as is (gpu/vulkan/draw.cpp); scissor: the generic and viewport ones.
    const float xscale = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0));
    const float xoffset = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 4));
    const float yscale = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 8));
    const float yoffset = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 12));
    const float zscale = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 16));
    const float zoffset = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 20));
    DkViewport vp;
    vp.x = (xoffset - xscale) * pass_scale;
    vp.width = 2.0f * xscale * pass_scale;
    vp.y = (yoffset - yscale) * pass_scale;
    vp.height = 2.0f * yscale * pass_scale;
    if (vp.width == 0.0f) vp.width = 1.0f;
    if (flip_viewport_) {
        vp.y += vp.height;
        vp.height = -vp.height;
    }
    if (vs_env.clip_space_dx) {
        vp.near = zoffset;
        vp.far = zoffset + zscale;
    } else {
        vp.near = zoffset - zscale;
        vp.far = zoffset + zscale;
    }
    vp.near = std::clamp(vp.near, 0.0f, 1.0f);
    vp.far = std::clamp(vp.far, 0.0f, 1.0f);
    if (!use_cache || !state_.has_vp || std::memcmp(&vp, &state_.vp, sizeof vp) != 0) {
        set_viewport(c, vp);
        state_.vp = vp;
        state_.has_vp = true;
    }
    const uint32_t tl = r(reg::PA_SC_GENERIC_SCISSOR_TL), br = r(reg::PA_SC_GENERIC_SCISSOR_TL + 4);
    const uint32_t vtl = r(reg::PA_SC_VPORT_SCISSOR_0_TL), vbr = r(reg::PA_SC_VPORT_SCISSOR_0_TL + 4);
    const int32_t x0 = static_cast<int32_t>(std::floor(static_cast<double>(std::max<int32_t>(tl & 0x7FFF, vtl & 0x7FFF)) * pass_scale));
    const int32_t y0 = static_cast<int32_t>(std::floor(static_cast<double>(std::max<int32_t>((tl >> 16) & 0x7FFF, (vtl >> 16) & 0x7FFF)) * pass_scale));
    int32_t x1 = static_cast<int32_t>(std::ceil(static_cast<double>(std::min<int32_t>(br & 0x7FFF, vbr & 0x7FFF)) * pass_scale));
    int32_t y1 = static_cast<int32_t>(std::ceil(static_cast<double>(std::min<int32_t>((br >> 16) & 0x7FFF, (vbr >> 16) & 0x7FFF)) * pass_scale));
    x1 = std::min<int32_t>(x1, static_cast<int32_t>(scaled_dim(pass_width, pass_scale)));
    y1 = std::min<int32_t>(y1, static_cast<int32_t>(scaled_dim(pass_height, pass_scale)));
    DkScissor sc = {static_cast<uint32_t>(x0), static_cast<uint32_t>(y0), static_cast<uint32_t>(std::max(x1 - x0, 0)),
                    static_cast<uint32_t>(std::max(y1 - y0, 0))};
    if (!use_cache || !state_.has_sc || std::memcmp(&sc, &state_.sc, sizeof sc) != 0) {
        dkCmdBufSetScissors(c, 0, &sc, 1);
        state_.sc = sc;
        state_.has_sc = true;
    }
    const float ps_val = std::max(dc.point_size, 1.0f);
    if (!use_cache || ps_val != state_.point_size) {
        dkCmdBufSetPointSize(c, ps_val);
        state_.point_size = ps_val;
    }
    const int re_val = restart_enabled ? 1 : 0;
    const uint32_t restart_val = idx_use_u16 ? 0xFFFFu : 0xFFFFFFFFu;
    if (!use_cache || re_val != state_.restart_enabled || (restart_enabled && restart_val != state_.restart_val)) {
        dkCmdBufSetPrimitiveRestart(c, restart_enabled, restart_val);
        state_.restart_enabled = re_val;
        state_.restart_val = restart_val;
    }
    if (indexed) dkCmdBufBindIdxBuffer(c, idx_use_u16 ? DkIdxFormat_Uint16 : DkIdxFormat_Uint32, index_gpu);

    // F2.3e (c'): the next draw into the scan source target, first with its own state into the self-test image.
    const bool replaying = replay_armed_ && color_count > 0 && colors[0] == scan_source_ && !rasterizer_discard &&
                           !stream_out;
    if (replaying) {
        char info[512];
        std::snprintf(info, sizeof info,
                      "prim %u, %u %s x%u, VS 0x%08X PS 0x%08X; target 0 GX2 0x%X %ux%u of %u, mask 0x%X; depth %s "
                      "(test %d write %d op %d), stencil %d; cull %d front %s; blend 0x%X (CB_BLEND0 0x%08X); "
                      "viewport %.1f,%.1f %.1fx%.1f z %.3f-%.3f; scissor %u,%u %ux%u; clip 0x%08X",
                      r(reg::VGT_PRIMITIVE_TYPE), d.count, indexed ? "indices" : "vertices", instances,
                      r(reg::SQ_PGM_START_VS) << 8, r(reg::SQ_PGM_START_PS) << 8, colors[0]->format, colors[0]->pitch,
                      colors[0]->height, color_count, target_mask, depth ? "bound" : "none", ds.depthTestEnable,
                      ds.depthWriteEnable, static_cast<int>(ds.depthCompareOp), ds.stencilTestEnable,
                      static_cast<int>(rs.cullMode), cw ? "CW" : "CCW", blend_mask, r(reg::CB_BLEND0_CONTROL), vp.x, vp.y,
                      vp.width, vp.height, vp.near, vp.far, sc.x, sc.y, sc.width, sc.height, r(reg::PA_CL_CLIP_CNTL));
        replay_info_ = info;
        replay(c, rs, prim, indexed, d.count, instances, depth, ds, sc, true, &vs->shader, &ps->shader, 1, false);
        // The title's own targets, shaders and state back for its draw.
        dkCmdBufBindShaders(c, DkStageFlag_GraphicsMask, stages, 2);
        dkCmdBufBindRenderTargets(c, color_views, color_count, depth ? &depth_view : nullptr);
        dkCmdBufBindRasterizerState(c, &rs);
        dkCmdBufBindColorState(c, &cs);
        dkCmdBufBindColorWriteState(c, &cws);
        dkCmdBufBindDepthStencilState(c, &ds);
        dkCmdBufSetScissors(c, 0, &sc, 1);
    }

    if (indexed) {
        dkCmdBufDrawIndexed(c, prim, d.count, instances, 0, 0, 0);
    } else {
        dkCmdBufDraw(c, prim, d.count, instances, 0, 0);
    }
    if (block_probe_on_ && color_count > 0 && block_probes_made_ < kBlockProbes) { // F2.5i
        const uint32_t hw = colors[0]->format & 0x3F;
        if (hw == 0x1F || hw == 0x22) {
            block_probe(c, *colors[0], regs, dc, vp, sc, ps->key);
            invalidate_state();
        }
    }
    if (replaying) { // F2.3e (c): and after it, stripped of depth, blend, cull and scissor; F2.3f (d), (e), (f)
        replay(c, rs, prim, indexed, d.count, instances, nullptr, ds, sc, false, &vs->shader, &ps->shader, 0, false);
        replay(c, rs, prim, indexed, d.count, instances, nullptr, ds, sc, false, &vs->shader, &st_solid_fs_, 2, false);
        replay(c, rs, DkPrimitive_Triangles, false, 3, 1, nullptr, ds, sc, false, &st_tri_vs_, &ps->shader, 3, false);
        replay_fresh_ = replay_fresh_count_ < kMaxFrameDumps && reload_fresh(*vs, fresh_vs_[replay_fresh_count_]) &&
                        reload_fresh(*ps, fresh_ps_[replay_fresh_count_]);
        if (replay_fresh_) {
            replay(c, rs, prim, indexed, d.count, instances, nullptr, ds, sc, false, &fresh_vs_[replay_fresh_count_],
                   &fresh_ps_[replay_fresh_count_], 4, true);
            ++replay_fresh_count_;
        }
        // F2.3g (g): our probe VS with the draw's own uniform and storage buffers (still bound), writing what it
        // reads into the readback block; the CPU's view of the same, now.
        // F2.3g (h): our triangle and a PS that only samples texture 0, as the title's PS does.
        dkCmdBufBindTexture(c, DkStage_Fragment, deko_abi::kTextureBinding, dkMakeTextureHandle(0, 0));
        replay(c, rs, DkPrimitive_Triangles, false, 3, 1, nullptr, ds, sc, false, &st_tri_vs_, &st_tex_fs_, 5, false);
        nx_barrier(c, DkBarrier_Full, 0); // (the last replay's copy read the self-test image)
        const DkShader* probe[2] = {&st_probe_vs_, &st_solid_fs_};
        dkCmdBufBindShaders(c, DkStageFlag_GraphicsMask, probe, 2);
        const DkBufExtents out = {dkMemBlockGetGpuAddr(readback_) + kProbeAt, kProbeBytes};
        dkCmdBufBindStorageBuffers(c, DkStage_Vertex, 6, &out, 1);
        dkCmdBufDraw(c, DkPrimitive_Triangles, 3, 1, 0, 0);
        nx_barrier(c, DkBarrier_Full, DkInvalidateFlags_L2Cache);
        probe_expect(dc);
        probe_ran_ = true;
        char keys[160];
        std::snprintf(keys, sizeof keys, "; VS key %016llx (%u GPRs, %u bytes), PS key %016llx (%u GPRs, %u bytes)",
                      static_cast<unsigned long long>(vs->key), vs->gprs, vs->code_size,
                      static_cast<unsigned long long>(ps->key), ps->gprs, ps->code_size);
        replay_info_ += keys;
        replay_armed_ = false;
        replay_done_ = true;
        invalidate_state();
    }
    if (stream_out) stream_out_pending_ = true;
    if (!rasterizer_discard) { // F2.4: what this draw rendered is newer than the memory under it
        const uint64_t now = ++stamp_;
        for (uint32_t i = 0; i < color_count; ++i) {
            const_cast<Target*>(colors[i])->written = now;
            const_cast<Target*>(colors[i])->written_frame = frame_number_;
            note_written(const_cast<Target*>(colors[i]));
        }
        if (depth && (ds.depthWriteEnable || ds.stencilTestEnable)) {
            const_cast<Target*>(depth)->written = now;
            const_cast<Target*>(depth)->written_frame = frame_number_;
        }
    }
    NX_STAT(++drawn_);
    if (kick_draws_ && ++since_kick_ >= kick_draws_) kick();
#ifndef TTT2_NX_NO_COUNTERS
    draw_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_draw).count();
#endif
}

// ----------------------------------------------------------------- scan-out and presentation

void DkRenderer::copy_to_scan_buffer(const gx2::ColorBuffer& buffer, uint32_t scan_target) {
    const host::nx::RcScope rc_scope_(host::nx::kRcScan); // S2-V
    if (scan_target != gx2::kScanTv || !scan_made_) return; // (the GamePad's screen is not shown)
    Target* t = color_target(buffer);
    if (t == nullptr) return;
    const uint32_t width = std::min<uint32_t>(buffer.surface.width, t->pitch);
    const uint32_t height = std::min<uint32_t>(buffer.surface.height, t->height);
    const uint32_t sw = std::min(static_cast<uint32_t>(std::floor(static_cast<double>(width) * t->scale + 1e-4)), t->img_w);
    const uint32_t sh = std::min(static_cast<uint32_t>(std::floor(static_cast<double>(height) * t->scale + 1e-4)), t->img_h);
    DkImageRect src_rect = {0, 0, 0, sw, sh, 1};
    host::nx::debug_state().scene_w.store(sw, std::memory_order_relaxed);
    host::nx::debug_state().scene_h.store(sh, std::memory_order_relaxed);
    scan_valid_ = true;
    scan_source_ = t;
    scan_src_rect_ = src_rect;
    ++scan_copies_;
    // P12: when not capturing GPU check BMP dumps, skip the intermediate blit into scan_ and blit directly
    // from scan_source_ into the swapchain image in present() (saves ~0.4-0.6 ms GPU + 2 Full barriers/frame).
    if (!gpu_check_) {
        scan_direct_ = true;
        return;
    }
    scan_direct_ = false;
    DkCmdBuf c = cmd();
    if (timing_) timing_mark(c, kLabelScan);
    nx_barrier(c, DkBarrier_Fragments, 0); // the target's rendering done before the 2D engine reads it
    DkImageView src, dst;
    dkImageViewDefaults(&src, &t->image);
    dkImageViewDefaults(&dst, &scan_);
    DkImageRect dst_rect = {0, 0, 0, kScreenWidth, kScreenHeight, 1};
    const uint32_t blit_flags = host::nx::debug_state().bilinear.load(std::memory_order_relaxed)
                                    ? static_cast<uint32_t>(DkBlitFlag_FilterLinear)
                                    : 0u;
    dkCmdBufBlitImage(c, &src, &src_rect, &dst, &dst_rect, blit_flags, 0);
}

// The frame: the TV scan buffer (or black before the title shows one) into a swapchain image, presented.
void DkRenderer::present(bool check) {
    so_ranges_prev_ = std::move(so_ranges_curr_);
    so_ranges_curr_.clear();
    auto t0 = std::chrono::steady_clock::now();
    host::nx::ft(host::nx::kFtAcquireBegin);
    const int image = dkQueueAcquireImage(queue_, swapchain_);
    host::nx::ft(host::nx::kFtAcquireEnd, static_cast<uint32_t>(image));
    acquire_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    DkCmdBuf c = cmd();
    if (timing_) timing_mark(c, kLabelPresent);
    DkImageView view;
    dkImageViewDefaults(&view, &fb_[image]);
    if (scan_valid_) {
        if (scan_direct_ && scan_source_ != nullptr && !scan_source_->evicted) {
            flush_pending_copy(c, scan_source_);
            const bool want_gsr1 =
                gsr1_ready_ && host::nx::debug_state().gsr1.load(std::memory_order_relaxed) &&
                (scan_src_rect_.width < kScreenWidth || scan_src_rect_.height < kScreenHeight);
            const bool want_fxaa =
                !want_gsr1 && fxaa_ready_ && host::nx::debug_state().fxaa.load(std::memory_order_relaxed);
            if (want_gsr1 || want_fxaa) {
                struct PresentParams {
                    float inv_src_x, inv_src_y, inv_dst_x, inv_dst_y;
                    float rect_x, rect_y, rect_w, rect_h;
                    float src_w, src_h, pad0, pad1;
                } params{
                    1.0f / static_cast<float>(scan_source_->img_w),
                    1.0f / static_cast<float>(scan_source_->img_h),
                    1.0f / static_cast<float>(kScreenWidth),
                    1.0f / static_cast<float>(kScreenHeight),
                    static_cast<float>(scan_src_rect_.x) / static_cast<float>(scan_source_->img_w),
                    static_cast<float>(scan_src_rect_.y) / static_cast<float>(scan_source_->img_h),
                    static_cast<float>(scan_src_rect_.width) / static_cast<float>(scan_source_->img_w),
                    static_cast<float>(scan_src_rect_.height) / static_cast<float>(scan_source_->img_h),
                    static_cast<float>(scan_source_->img_w),
                    static_cast<float>(scan_source_->img_h),
                    0.0f,
                    0.0f,
                };
                DkGpuAddr params_gpu = 0;
                if (uint8_t* p = arena(sizeof params, DK_UNIFORM_BUF_ALIGNMENT, params_gpu)) {
                    std::memcpy(p, &params, sizeof params);
                    c = cmd();
                    if (scan_source_->fxaa_descriptor == 0) {
                        DkImageView src;
                        dkImageViewDefaults(&src, &scan_source_->image);
                        scan_source_->fxaa_descriptor = write_image_descriptor(src);
                    }
                    uint32_t inv_flags = DkInvalidateFlags_Image;
                    if (descriptors_written_) {
                        inv_flags |= DkInvalidateFlags_Descriptors;
                        descriptors_written_ = false;
                    }
                    nx_barrier(c, DkBarrier_Fragments, inv_flags);
                    const DkImageView* target_view = &view;
                    dkCmdBufBindRenderTargets(c, &target_view, 1, nullptr);
                    const DkViewport vp = {0.0f, 0.0f, static_cast<float>(kScreenWidth),
                                           static_cast<float>(kScreenHeight), 0.0f, 1.0f};
                    const DkScissor sc = {0, 0, kScreenWidth, kScreenHeight};
                    dkCmdBufSetViewports(c, 0, &vp, 1);
                    dkCmdBufSetScissors(c, 0, &sc, 1);
                    DkRasterizerState rs;
                    dkRasterizerStateDefaults(&rs);
                    rs.cullMode = DkFace_None;
                    dkCmdBufBindRasterizerState(c, &rs);
                    DkColorState cs;
                    dkColorStateDefaults(&cs);
                    dkCmdBufBindColorState(c, &cs);
                    DkColorWriteState cws;
                    dkColorWriteStateDefaults(&cws);
                    dkCmdBufBindColorWriteState(c, &cws);
                    DkDepthStencilState ds;
                    dkDepthStencilStateDefaults(&ds);
                    ds.depthTestEnable = false;
                    ds.depthWriteEnable = false;
                    dkCmdBufBindDepthStencilState(c, &ds);
                    const DkShader* stages[2] = {&st_tri_vs_, want_gsr1 ? &gsr1_fs_ : &fxaa_fs_};
                    dkCmdBufBindShaders(c, DkStageFlag_GraphicsMask, stages, 2);
                    const DkResHandle tex_h = dkMakeTextureHandle(scan_source_->fxaa_descriptor, fxaa_sampler_);
                    dkCmdBufBindTextures(c, DkStage_Fragment, 0, &tex_h, 1);
                    const DkBufExtents ubo = {params_gpu, sizeof params};
                    dkCmdBufBindUniformBuffers(c, DkStage_Fragment, 0, &ubo, 1);
                    dkCmdBufDraw(c, DkPrimitive_Triangles, 3, 1, 0, 0);
                    nx_barrier(c, DkBarrier_Fragments, 0);
                    invalidate_state();
                }
            } else {
                nx_barrier(c, DkBarrier_Fragments, 0);
                DkImageView src;
                dkImageViewDefaults(&src, &scan_source_->image);
                DkImageRect dst_rect = {0, 0, 0, kScreenWidth, kScreenHeight, 1};
                const uint32_t blit_flags = host::nx::debug_state().bilinear.load(std::memory_order_relaxed)
                                                ? static_cast<uint32_t>(DkBlitFlag_FilterLinear)
                                                : 0u;
                dkCmdBufBlitImage(c, &src, &scan_src_rect_, &view, &dst_rect, blit_flags, 0);
                nx_barrier(c, DkBarrier_Fragments, 0);
            }
        } else {
            nx_barrier(c, DkBarrier_Full, 0);
            DkImageView scan;
            dkImageViewDefaults(&scan, &scan_);
            DkImageRect rect = {0, 0, 0, kScreenWidth, kScreenHeight, 1};
            dkCmdBufCopyImage(c, &scan, &rect, &view, &rect, 0);
            nx_barrier(c, DkBarrier_Full, 0);
        }
    }
    const DkImageView* target = &view;
    dkCmdBufBindRenderTargets(c, &target, 1, nullptr);
    if (!scan_valid_) {
        DkScissor all = {0, 0, kScreenWidth, kScreenHeight};
        dkCmdBufSetScissors(c, 0, &all, 1);
        dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, 0.0f, 0.0f, 0.0f, 1.0f);
    }
    // (S2-T: the white mark moving across the bottom, F2.2b, is gone: the user asked; the HUD shows frames advancing.)
    // F2.5n: the diagnostic on screen, top left: one red square per category, then the PS index as yellow squares
    // (tens) and green ones (units).
    if (host::nx::g_diag_combo.load(std::memory_order_relaxed)) { // combination held: blue square
        DkScissor sq = {8, 60, 20, 20};
        dkCmdBufSetScissors(c, 0, &sq, 1);
        dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, 0.0f, 0.4f, 1.0f, 1.0f);
    }
    if (diag_category_ != 0 && diag_category_ != 8) { // (G153: category 8 is shown by the HUD's third line)
        for (uint32_t i = 0; i < diag_category_; ++i) {
            DkScissor sq = {8 + i * 28, 8, 20, 20};
            dkCmdBufSetScissors(c, 0, &sq, 1);
            dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, 1.0f, 0.0f, 0.0f, 1.0f);
        }
        uint32_t x = 8;
        for (uint32_t i = 0; i < diag_index_ / 10; ++i, x += 20) {
            DkScissor sq = {x, 36, 14, 14};
            dkCmdBufSetScissors(c, 0, &sq, 1);
            dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, 1.0f, 1.0f, 0.0f, 1.0f);
        }
        for (uint32_t i = 0; i < diag_index_ % 10; ++i, x += 20) {
            DkScissor sq = {x, 36, 14, 14};
            dkCmdBufSetScissors(c, 0, &sq, 1);
            dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, 0.0f, 1.0f, 0.0f, 1.0f);
        }
    }
    // P4b: lightweight R3 debug menu & HUD overlay (zero work when both are disabled).
    if (overlay_made_) {
        const auto& ds = host::nx::debug_state();
        const bool vis = ds.menu_open.load(std::memory_order_relaxed) || ds.hud_enabled.load(std::memory_order_relaxed);
        if (vis) {
            const auto now_ov = std::chrono::steady_clock::now();
            const uint32_t gen = ds.dirty_gen.load(std::memory_order_relaxed);
            if (gen != overlay_gen_ || overlay_h_ == 0 ||
                std::chrono::duration<double>(now_ov - overlay_last_).count() >= 0.25) {
                overlay_gen_ = gen;
                overlay_last_ = now_ov;
                auto* cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(overlay_buf_));
                overlay_h_ = host::nx::debug_menu_render(cpu);
                if (overlay_h_ > 0) {
                    DkImageView ov_view;
                    dkImageViewDefaults(&ov_view, &overlay_img_);
                    const DkCopyBuf src_buf = {dkMemBlockGetGpuAddr(overlay_buf_), host::nx::kDebugOverlayW * 4, overlay_h_};
                    const DkImageRect dst_r = {0, 0, 0, host::nx::kDebugOverlayW, overlay_h_, 1};
                    dkCmdBufCopyBufferToImage(c, &src_buf, &ov_view, &dst_r, 0);
                    nx_barrier(c, DkBarrier_Full, DkInvalidateFlags_Image);
                }
            }
            if (overlay_h_ > 0) {
                DkImageView ov_view;
                dkImageViewDefaults(&ov_view, &overlay_img_);
                const DkImageRect src_r = {0, 0, 0, host::nx::kDebugOverlayW, overlay_h_, 1};
                const DkImageRect dst_r = {16, 16, 0, host::nx::kDebugOverlayW, overlay_h_, 1};
                dkCmdBufBlitImage(c, &ov_view, &src_r, &view, &dst_r, 0, 0);
            }
        }
    }
    // G143 (PAINT): the gyro pointer, a cross (black edge, white or yellow while touching), on the composed image.
    if (const auto& ds = host::nx::debug_state(); ds.pointer_active.load(std::memory_order_relaxed)) { // G144 a
        // (the swapchain image is the bound target here, as for the diagnostic squares above; after the overlay's blit)
        nx_barrier(c, DkBarrier_Fragments, 0);
        const int px = static_cast<int>(ds.pointer_x.load(std::memory_order_relaxed) * (kScreenWidth - 1));
        const int py = static_cast<int>(ds.pointer_y.load(std::memory_order_relaxed) * (kScreenHeight - 1));
        const bool down = ds.pointer_down.load(std::memory_order_relaxed);
        auto bar = [&](int x, int y, int w, int h, float r, float g, float b) {
            const int x0 = std::clamp(x, 0, static_cast<int>(kScreenWidth)), y0 = std::clamp(y, 0, static_cast<int>(kScreenHeight));
            const int x1 = std::clamp(x + w, 0, static_cast<int>(kScreenWidth)), y1 = std::clamp(y + h, 0, static_cast<int>(kScreenHeight));
            if (x1 <= x0 || y1 <= y0) return;
            DkScissor sq = {static_cast<uint32_t>(x0), static_cast<uint32_t>(y0), static_cast<uint32_t>(x1 - x0),
                            static_cast<uint32_t>(y1 - y0)};
            dkCmdBufSetScissors(c, 0, &sq, 1);
            dkCmdBufClearColorFloat(c, 0, DkColorMask_RGBA, r, g, b, 1.0f);
        };
        bar(px - 13, py - 3, 27, 7, 0.0f, 0.0f, 0.0f);
        bar(px - 3, py - 13, 7, 27, 0.0f, 0.0f, 0.0f);
        const float cb = down ? 0.0f : 1.0f;
        bar(px - 11, py - 1, 23, 3, 1.0f, 1.0f, cb);
        bar(px - 1, py - 11, 3, 23, 1.0f, 1.0f, cb);
        state_.rt_valid = false;
        state_.has_sc = false;
    }
    // F2.3c: the scan image and the composed swapchain image, read back (before presenting it).
    const bool dump = check && frame_dumps_ < kMaxFrameDumps;
    if (dump) {
        const DkGpuAddr rb = dkMemBlockGetGpuAddr(readback_);
        nx_barrier(c, DkBarrier_Full, 0);
        DkImageRect rect = {0, 0, 0, kScreenWidth, kScreenHeight, 1};
        const DkCopyBuf to_scan = {rb, 0, 0}, to_fb = {rb + kImageBytes, 0, 0};
        if (scan_valid_) {
            DkImageView scan;
            dkImageViewDefaults(&scan, &scan_);
            dkCmdBufCopyImageToBuffer(c, &scan, &rect, &to_scan, 0);
        }
        dkCmdBufCopyImageToBuffer(c, &view, &rect, &to_fb, 0);
        // F2.3d: the target behind the scan image, as many of its rows as fit (packed, in its own format).
        if (scan_source_ != nullptr) {
            const Target& t = *scan_source_;
            const uint32_t row = t.pitch * std::max<uint32_t>(t.f.bytes, 1);
            source_rows_ = std::min<uint32_t>(t.height, kImageBytes / row);
            DkImageView src;
            dkImageViewDefaults(&src, &t.image);
            DkImageRect src_rect = {0, 0, 0, t.pitch, source_rows_, 1};
            const DkCopyBuf to_src = {rb + 2 * kImageBytes, 0, 0};
            dkCmdBufCopyImageToBuffer(c, &src, &src_rect, &to_src, 0);
        }
    }
    const uint64_t value = flush();
    if (dump) {
        wait_for(value);
        auto* rb = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(readback_));
        armDCacheFlush(rb, 3 * kImageBytes); // (lines read at the last check would be stale)
        uint32_t scan_lit = 0, scan_first = 0, fb_lit = 0, fb_first = 0;
        if (scan_valid_) image_summary(rb, scan_lit, scan_first);
        image_summary(rb + kImageBytes, fb_lit, fb_first);
        std::fprintf(stderr, "ttt2: deko3d: check: frame %02u; scan %s, %u pixels not black (first 0x%08X); "
                             "swapchain image %u pixels not black (first 0x%08X)\n",
                     frame_dumps_, scan_valid_ ? "valid" : "never copied", scan_lit, scan_first, fb_lit, fb_first);
        std::vector<DumpFile> files;
        char path[128];
        if (scan_valid_) {
            std::snprintf(path, sizeof path, "%s/%02u_scan.bmp", kFramesDir, frame_dumps_);
            files.push_back({path, make_bmp(rb, kScreenWidth, kScreenHeight)});
        }
        std::snprintf(path, sizeof path, "%s/%02u_fb.bmp", kFramesDir, frame_dumps_);
        files.push_back({path, make_bmp(rb + kImageBytes, kScreenWidth, kScreenHeight)});
        if (scan_source_ != nullptr) {
            const Target& t = *scan_source_;
            const uint8_t* src = rb + 2 * kImageBytes;
            const size_t bytes = static_cast<size_t>(t.pitch) * std::max<uint32_t>(t.f.bytes, 1) * source_rows_;
            uint32_t nonzero = 0, first = 0;
            words_summary(src, bytes, nonzero, first);
            std::fprintf(stderr, "ttt2: deko3d: check: scan source target at 0x%08X, GX2 format 0x%X (deko %d, %u bytes), "
                                 "%ux%u tile mode %u; %u rows read: %u of %zu words not zero (first 0x%08X)\n",
                         t.address, t.format, static_cast<int>(t.f.format), t.f.bytes, t.pitch, t.height, t.tile_mode,
                         source_rows_, nonzero, bytes / 4, first);
            if (t.f.bytes == 4) {
                std::snprintf(path, sizeof path, "%s/%02u_source.bmp", kFramesDir, frame_dumps_);
                files.push_back({path, make_bmp(src, t.pitch, source_rows_)});
            }
        } else {
            std::fprintf(stderr, "ttt2: deko3d: check: no scan source target yet\n");
        }
        const bool queued = write_files_async(std::move(files));
        std::fprintf(stderr, "ttt2: deko3d: check: frame %02u images %s\n", frame_dumps_,
                     queued ? "queued for writing" : "NOT written (the previous ones are still being written)");
        std::fflush(stderr);
        if (queued) ++frame_dumps_;
    }
    t0 = std::chrono::steady_clock::now();
    dkQueuePresentImage(queue_, swapchain_, image);
    gpu::note_present(); // build 5: against the real blanks (TTT2_NX_HOST_VSYNC)
    host::nx::ft(host::nx::kFtPresent, static_cast<uint32_t>(value));
    present_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++presented_;
}

// F2.3c: the GPU copies a guest range from its memblock (MEM2 or MEM1) and the copy is compared with what the
// CPU reads there, as it is and after cleaning the CPU's cache for the range. Differences left after cleaning
// mean the GPU reads other memory than the CPU (or the title rewrote the range in between: constants change
// every frame, static data and most vertex buffers do not).
void DkRenderer::guest_check(const char* what, const latte::abi::Buffer& b, uint32_t slot) {
    if (b.size == 0) {
        std::fprintf(stderr, "ttt2: deko3d: check %s: no range yet\n", what);
        return;
    }
    const bool mem2 = b.address_hi == deko_abi::kRegionMem2;
    const uint32_t base = mem2 ? layout::kMem2Base : layout::kMem1Base;
    const uint32_t region_size = mem2 ? layout::kMem2End - layout::kMem2Base : layout::kMem1Size;
    const uint32_t start = b.address_lo & ~0xFFu;
    if (start >= region_size) return;
    const uint32_t size = std::min({kGuestCheckBytes, b.address_lo - start + b.size, region_size - start}) & ~3u;
    if (size == 0 || !guest_memory_committed(base + start, size)) {
        std::fprintf(stderr, "ttt2: deko3d: check %s at 0x%08X: not committed\n", what, base + start);
        return;
    }
    const uint32_t at = kGuestCheckAt + slot * kGuestCheckBytes;
    const DkGpuAddr dst = dkMemBlockGetGpuAddr(readback_) + at;
    auto* gpu = reinterpret_cast<const uint32_t*>(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(readback_)) + at);
    const auto* cpu = reinterpret_cast<const uint32_t*>(guest_pointer(base + start));
    const DkGpuAddr src = dkMemBlockGetGpuAddr(mem2 ? mem2_ : mem1_) + start;
    const uint32_t words = size / 4;
    const auto copy = [&] {
        DkCmdBuf c = cmd();
        nx_barrier(c, DkBarrier_Full, 0);
        dkCmdBufCopyBuffer(c, src, dst, size);
        wait_for(flush());
        armDCacheFlush(const_cast<uint32_t*>(gpu), size);
    };
    const auto differ = [&] {
        uint32_t n = 0;
        for (uint32_t i = 0; i < words; ++i) n += gpu[i] != cpu[i];
        return n;
    };
    copy();
    const uint32_t before = differ();
    armDCacheFlush(const_cast<uint32_t*>(cpu), size);
    copy();
    const uint32_t after = differ();
    uint32_t gpu_nonzero = 0, cpu_nonzero = 0;
    for (uint32_t i = 0; i < words; ++i) {
        gpu_nonzero += gpu[i] != 0;
        cpu_nonzero += cpu[i] != 0;
    }
    std::fprintf(stderr, "ttt2: deko3d: check %s at 0x%08X (%u words): %u differ, %u after cleaning the CPU cache; "
                         "not zero: GPU %u, CPU %u; first words GPU %08X %08X CPU %08X %08X\n",
                 what, base + start, words, before, after, gpu_nonzero, cpu_nonzero, gpu[0], gpu[1], cpu[0], cpu[1]);
}

// ----------------------------------------------------------------- F2.3e: draw self-test

// The self-test readback areas filled with a marker (CDCDCDCD), so that a copy that never landed shows as such
// (in Ryujinx a replay once read back what an earlier test had left there).
void DkRenderer::mark_selftest_readback(uint32_t images) {
    auto* rb = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(readback_)) + kSelfTestAt;
    std::memset(rb, 0xCD, static_cast<size_t>(images) * kImageBytes);
    armDCacheFlush(rb, images * kImageBytes);
}

// F2.3h: a viewport for deko3d with a positive size, the flips done by the viewport swizzle. dkCmdBufSetViewports
// also sets the hardware viewport clip from x, y, width and height as unsigned integers: a negative height (the
// Latte transform of most title draws: y 720, height -720) gave a clip rectangle starting at y 720, which clipped
// everything on the console (F2.3a-g: no title draw ever showed) and nothing in Ryujinx.
void DkRenderer::set_viewport(DkCmdBuf c, DkViewport vp) {
    DkViewportSwizzle sw = {DkSwizzle_PositiveX, DkSwizzle_PositiveY, DkSwizzle_PositiveZ, DkSwizzle_PositiveW};
    if (vp.width < 0.0f) {
        vp.x += vp.width;
        vp.width = -vp.width;
        sw.x = DkSwizzle_NegativeX;
    }
    if (vp.height < 0.0f) {
        vp.y += vp.height;
        vp.height = -vp.height;
        sw.y = DkSwizzle_NegativeY;
    }
    dkCmdBufSetViewports(c, 0, &vp, 1);
    dkCmdBufSetViewportSwizzles(c, 0, &sw, 1);
}

// A DKSH of the build (selftest/*.glsl) into the code memory.
bool DkRenderer::load_embedded(DkShader& s, const uint8_t* dksh, uint32_t size) {
    DkshHeader h;
    if (size < sizeof h) return false;
    std::memcpy(&h, dksh, sizeof h);
    const uint32_t at = (code_used_ + DK_SHADER_CODE_ALIGNMENT - 1) & ~(DK_SHADER_CODE_ALIGNMENT - 1);
    if (h.control_sz + h.code_sz > size || at + h.code_sz + DK_SHADER_CODE_UNUSABLE_SIZE > kCodeMemory) return false;
    std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(code_)) + at, dksh + h.control_sz, h.code_sz);
    code_used_ = at + h.code_sz;
    DkShaderMaker sm;
    dkShaderMakerDefaults(&sm, code_, at);
    sm.control = dksh;
    dkShaderInitialize(&s, &sm);
    return true;
}

// (a) without buffers, or (b) reading MEM2 in both stages with a uniform buffer; the image read back into the
// self-test area of the readback block.
void DkRenderer::self_test_draw(bool guest) {
    struct Test {
        uint32_t probe[4];
        float ok[4], vs_bad[4], ps_bad[4], both_bad[4];
    } t = {{0, 0, 0, 0}, {0, 1, 0, 1}, {1, 0, 0, 1}, {1, 0, 1, 1}, {1, 1, 1, 1}};
    DkGpuAddr ubo = 0;
    if (guest) {
        // A word of the last draw's vertex buffer (far into MEM2, where the title's data is) and a vec4 of the
        // static data at its start, as the CPU reads them (its cache cleaned first).
        const latte::abi::Buffer& vb = check_ranges_[0];
        uint32_t word = vb.size && vb.address_hi == deko_abi::kRegionMem2 ? vb.address_lo & ~3u : 0;
        if (!guest_memory_committed(layout::kMem2Base + word, 4)) word = 0;
        auto* m2 = reinterpret_cast<uint32_t*>(guest_pointer(layout::kMem2Base));
        armDCacheFlush(m2 + word / 4, 4);
        armDCacheFlush(m2, kGuestCheckBytes);
        uint32_t vec = 0;
        for (uint32_t i = 1; i < kGuestCheckBytes / 16; ++i) {
            if (m2[i * 4] != 0) {
                vec = i;
                break;
            }
        }
        t.probe[0] = word / 4;
        t.probe[1] = m2[word / 4];
        t.probe[2] = vec;
        t.probe[3] = m2[vec * 4];
        std::fprintf(stderr, "ttt2: deko3d: self-test (b) probes: word at 0x%08X = %08X, vec4 at 0x%08X = %08X\n",
                     layout::kMem2Base + word, t.probe[1], layout::kMem2Base + vec * 16, t.probe[3]);
        uint8_t* p = arena(sizeof t, DK_UNIFORM_BUF_ALIGNMENT, ubo);
        if (p == nullptr) return;
        std::memcpy(p, &t, sizeof t);
    }
    mark_selftest_readback(1);
    DkCmdBuf c = cmd();
    DkImageView view;
    dkImageViewDefaults(&view, &st_image_);
    const DkImageView* v = &view;
    dkCmdBufBindRenderTargets(c, &v, 1, nullptr);
    DkScissor all = {0, 0, kScreenWidth, kScreenHeight};
    dkCmdBufSetScissors(c, 0, &all, 1);
    dkCmdBufClearColor(c, 0, DkColorMask_RGBA, kSelfTestClearF);
    const DkShader* stages[2] = {guest ? &st_guest_vs_ : &st_tri_vs_, guest ? &st_guest_fs_ : &st_solid_fs_};
    dkCmdBufBindShaders(c, DkStageFlag_GraphicsMask, stages, 2);
    if (guest) {
        const DkBufExtents u = {ubo, static_cast<uint32_t>(sizeof t)};
        dkCmdBufBindUniformBuffers(c, DkStage_Vertex, 0, &u, 1);
        dkCmdBufBindUniformBuffers(c, DkStage_Fragment, 0, &u, 1);
        const DkGpuAddr m2 = dkMemBlockGetGpuAddr(mem2_);
        const uint32_t m2_size = layout::kMem2End - layout::kMem2Base;
        const DkBufExtents g[2] = {{m2, m2_size}, {m2, m2_size}};
        dkCmdBufBindStorageBuffers(c, DkStage_Vertex, 0, g, 2);
        dkCmdBufBindStorageBuffers(c, DkStage_Fragment, 0, g, 2);
    }
    DkRasterizerState rs;
    dkRasterizerStateDefaults(&rs);
    rs.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(c, &rs);
    DkColorState cs;
    dkColorStateDefaults(&cs);
    dkCmdBufBindColorState(c, &cs);
    DkColorWriteState cws;
    dkColorWriteStateDefaults(&cws);
    dkCmdBufBindColorWriteState(c, &cws);
    DkDepthStencilState ds;
    dkDepthStencilStateDefaults(&ds);
    ds.depthTestEnable = ds.depthWriteEnable = false;
    dkCmdBufBindDepthStencilState(c, &ds);
    set_viewport(c, {0, 0, static_cast<float>(kScreenWidth), static_cast<float>(kScreenHeight), 0, 1});
    dkCmdBufBindVtxAttribState(c, nullptr, 0);
    dkCmdBufBindVtxBufferState(c, nullptr, 0);
    dkCmdBufSetPrimitiveRestart(c, false, 0xFFFFFFFFu);
    dkCmdBufDraw(c, DkPrimitive_Triangles, 3, 1, 0, 0);
    nx_barrier(c, DkBarrier_Full, 0);
    DkImageRect rect = {0, 0, 0, kScreenWidth, kScreenHeight, 1};
    const DkCopyBuf to = {dkMemBlockGetGpuAddr(readback_) + kSelfTestAt, 0, 0};
    dkCmdBufCopyImageToBuffer(c, &view, &rect, &to, 0);
    wait_for(flush());
    auto* rb = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(readback_)) + kSelfTestAt;
    armDCacheFlush(rb, kImageBytes);
    uint32_t changed = 0;
    const std::string top = pixel_histogram(rb, kScreenWidth * kScreenHeight, kSelfTestClear, changed);
    std::fprintf(stderr, "ttt2: deko3d: self-test (%c) %s: %u of %u pixels changed; values %s\n", guest ? 'b' : 'a',
                 guest ? "MEM2 storage buffers + uniform buffer (FF00FF00 ok, FF0000FF VS wrong, FFFF00FF PS wrong, "
                         "FFFFFFFF both)"
                       : "fixed triangle (FF00FFFF expected)",
                 changed, kScreenWidth * kScreenHeight, top.c_str());
}

void DkRenderer::self_test() {
    if (!selftest_ok_) return;
    self_test_draw(false);
    self_test_draw(true);
    std::fprintf(stderr, "ttt2: deko3d: self-test: %llu cache invalidations since the last heartbeat\n",
                 static_cast<unsigned long long>(invalidations_));
    invalidations_ = 0;
    if (scan_source_ != nullptr) { // (c) and (c') with the next draw into it
        mark_selftest_readback(kReplays);
        auto* pr = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(readback_)) + kProbeAt;
        std::memset(pr, 0xCD, kProbeBytes);
        armDCacheFlush(pr, kProbeBytes);
        probe_ran_ = false;
        replay_armed_ = true;
    }
    std::fflush(stderr);
}

// (c') before the title's draw: its own state, the self-test image as target 0, its depth buffer tested but not
// written (nor stencil), so that its draw is unchanged; (c) after it: no depth, no blend, no cull, all the image.
// Each copied to its readback area.
// F2.3f: `vs`/`ps` are bound first (the title's, or ours to tell its VS from its PS, or fresh copies of its code),
// `slot` is the readback area, `invalidate` drops the GPU's shader cache before the draw.
void DkRenderer::replay(DkCmdBuf c, const DkRasterizerState& rs, DkPrimitive prim, bool indexed, uint32_t count,
                        uint32_t instances, const Target* depth, const DkDepthStencilState& ds, const DkScissor& sc, bool before,
                        const DkShader* vs, const DkShader* ps, uint32_t slot, bool invalidate) {
    const DkShader* stages[2] = {vs, ps};
    dkCmdBufBindShaders(c, DkStageFlag_GraphicsMask, stages, 2);
    if (invalidate) nx_barrier(c, DkBarrier_None, DkInvalidateFlags_Shader | DkInvalidateFlags_Descriptors);
    DkImageView view, depth_view;
    dkImageViewDefaults(&view, &st_image_);
    const DkImageView* v = &view;
    if (depth) dkImageViewDefaults(&depth_view, &depth->image);
    dkCmdBufBindRenderTargets(c, &v, 1, depth ? &depth_view : nullptr);
    DkScissor all = {0, 0, kScreenWidth, kScreenHeight};
    dkCmdBufSetScissors(c, 0, &all, 1);
    dkCmdBufClearColor(c, 0, DkColorMask_RGBA, kSelfTestClearF);
    DkDepthStencilState d = ds;
    d.depthWriteEnable = false;
    d.stencilTestEnable = false;
    if (!before) {
        DkRasterizerState r = rs;
        r.cullMode = DkFace_None;
        r.rasterizerEnable = 1;
        dkCmdBufBindRasterizerState(c, &r);
        DkColorState cs;
        dkColorStateDefaults(&cs);
        dkCmdBufBindColorState(c, &cs);
        DkColorWriteState cws;
        dkColorWriteStateDefaults(&cws);
        dkCmdBufBindColorWriteState(c, &cws);
        d.depthTestEnable = false;
    }
    dkCmdBufBindDepthStencilState(c, &d);
    if (before) dkCmdBufSetScissors(c, 0, &sc, 1); // (its own; the whole image was for the clear)
    if (indexed) {
        dkCmdBufDrawIndexed(c, prim, count, instances, 0, 0, 0);
    } else {
        dkCmdBufDraw(c, prim, count, instances, 0, 0);
    }
    nx_barrier(c, DkBarrier_Full, 0);
    DkImageRect rect = {0, 0, 0, kScreenWidth, kScreenHeight, 1};
    const DkCopyBuf to = {dkMemBlockGetGpuAddr(readback_) + kSelfTestAt + slot * kImageBytes, 0, 0};
    dkCmdBufCopyImageToBuffer(c, &view, &rect, &to, 0);
}

// F2.3f: a shader of the title loaded again from shaders.dkc into fresh code memory, DK_SHADER_CODE_UNUSABLE_SIZE
// clear of the code before and after it (the GPU prefetches that far past a shader's end).
bool DkRenderer::reload_fresh(const Shader& s, DkShader& out) {
    if (s.dkc_offset == 0 && s.dkc_size == 0) return false;
    DkshHeader h;
    std::memcpy(&h, dkc_.data() + s.dkc_offset, sizeof h);
    const uint32_t at = (code_used_ + DK_SHADER_CODE_UNUSABLE_SIZE + DK_SHADER_CODE_ALIGNMENT - 1) &
                        ~(DK_SHADER_CODE_ALIGNMENT - 1);
    if (at + h.code_sz + 2 * DK_SHADER_CODE_UNUSABLE_SIZE > kCodeMemory) return false;
    std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(code_)) + at, dkc_.data() + s.dkc_offset + h.control_sz, h.code_sz);
    code_used_ = at + h.code_sz + DK_SHADER_CODE_UNUSABLE_SIZE;
    code_loaded_ = true;
    DkShaderMaker sm;
    dkShaderMakerDefaults(&sm, code_, at);
    sm.control = dkc_.data() + s.dkc_offset;
    dkShaderInitialize(&out, &sm);
    return true;
}

// F2.3g (g): what st_probe_vs.glsl should read, from the CPU: the draw's constants and guest memory as the
// shader addresses it (gload/kc of latte/translate.cpp, deko dialect); words outside committed memory read zero.
void DkRenderer::probe_expect(const latte::abi::DrawConstants& dc) {
    static_assert(sizeof(latte::abi::DrawConstants) == 87 * 16, "DrawConstants is not the 87 uvec4 of the GLSL");
    std::memset(probe_cpu_, 0, sizeof probe_cpu_);
    std::memcpy(probe_cpu_, &dc, sizeof dc);
    const auto word = [](uint32_t region, uint32_t i) -> uint32_t {
        const uint32_t base = region == 0 ? layout::kMem2Base : layout::kMem1Base;
        const uint32_t size = region == 0 ? layout::kMem2End - layout::kMem2Base : layout::kMem1Size;
        if (i >= size / 4 || !guest_memory_committed(base + i * 4, 4)) return 0;
        uint32_t v;
        std::memcpy(&v, guest_base() + base + i * 4, 4);
        return v;
    };
    const auto gload = [&](const latte::abi::Buffer& b, uint32_t off, uint32_t n) -> uint32_t {
        if (off + n > b.size) return 0;
        const uint32_t a = off + (b.address_lo & 3), i = (b.address_lo >> 2) + (a >> 2), sh = (a & 3) * 8;
        uint32_t v = word(b.address_hi, i);
        if (sh != 0) v = (v >> sh) | (word(b.address_hi, i + 1) << (32 - sh));
        return v;
    };
    const auto kc = [&](const latte::abi::Buffer& b, uint32_t index, uint32_t* out) {
        for (uint32_t j = 0; j < 4; ++j) {
            out[j] = index * 16 + 16 > b.size ? 0xDEADBEEFu : word(b.address_hi, ((b.address_lo >> 4) + index) * 4 + j);
        }
    };
    for (uint32_t v = 0; v < 4; ++v) {
        const uint32_t off = (v + dc.base_vertex) * dc.vb[0].stride;
        for (uint32_t j = 0; j < 4; ++j) probe_cpu_[(87 + v) * 4 + j] = gload(dc.vb[0], off + j * 4, 4);
    }
    for (uint32_t b = 0; b < 4; ++b)
        for (uint32_t k = 0; k < 4; ++k) kc(dc.vs_cb[b], k, &probe_cpu_[(91 + b * 4 + k) * 4]);
    for (uint32_t b = 0; b < 2; ++b)
        for (uint32_t k = 0; k < 4; ++k) kc(dc.ps_cb[b], k, &probe_cpu_[(107 + b * 4 + k) * 4]);
    for (uint32_t j = 0; j < 4; ++j) probe_cpu_[115 * 4 + j] = 0x600DF00Du;
}

void DkRenderer::replay_report() {
    replay_done_ = false;
    wait_for(flush());
    auto* rb = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(readback_)) + kSelfTestAt;
    armDCacheFlush(rb, kReplays * kImageBytes);
    static const char* const kWhat[kReplays] = {
        "(c) no depth/blend/cull, whole scissor",
        "(c') its own state (depth/stencil writes off)",
        "(d) its VS + our yellow PS, stripped (FF00FFFF: its VS places the geometry)",
        "(e) our full-screen VS + its PS, stripped (changes: its PS writes)",
        "(f) its VS and PS reloaded into fresh code memory, shader cache invalidated, stripped",
        "(h) our full-screen VS + our PS sampling texture 0 (FF7F7F7F: textures work)",
    };
    static const char* const kFile[kReplays] = {"stripped", "own", "vs_yellow", "ps_fullscreen", "fresh", "texture"};
    std::fprintf(stderr, "ttt2: deko3d: self-test (c) replayed draw: %s\n", replay_info_.c_str());
    uint32_t changed[kReplays] = {};
    bool any = false;
    for (uint32_t i = 0; i < kReplays; ++i) {
        if (i == 4 && !replay_fresh_) {
            std::fprintf(stderr, "ttt2: deko3d: self-test %s: not run (no code memory or no dkc entry)\n", kWhat[i]);
            continue;
        }
        const std::string top = pixel_histogram(rb + i * kImageBytes, kScreenWidth * kScreenHeight, kSelfTestClear, changed[i]);
        std::fprintf(stderr, "ttt2: deko3d: self-test %s: %u pixels changed; values %s\n", kWhat[i], changed[i], top.c_str());
        any |= changed[i] != 0;
    }
    if (probe_ran_) { // F2.3g (g)
        auto* pr = reinterpret_cast<const uint32_t*>(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(readback_)) + kProbeAt);
        armDCacheFlush(const_cast<uint32_t*>(pr), kProbeBytes);
        static const struct { const char* what; uint32_t first, count; } kParts[] = {
            {"DrawConstants", 0, 87}, {"vb[0] vertices 0-3", 87, 4}, {"VS banks 0-3 vec4s 0-3", 91, 16},
            {"PS banks 0-1 vec4s 0-3", 107, 8}, {"end marker", 115, 1}};
        for (const auto& part : kParts) {
            uint32_t differ = 0, first = UINT32_MAX;
            for (uint32_t v = part.first; v < part.first + part.count; ++v) {
                if (std::memcmp(pr + v * 4, probe_cpu_ + v * 4, 16) != 0) {
                    ++differ;
                    if (first == UINT32_MAX) first = v;
                }
            }
            char detail[160] = "";
            if (first != UINT32_MAX) {
                const uint32_t* g = pr + first * 4;
                const uint32_t* e = probe_cpu_ + first * 4;
                std::snprintf(detail, sizeof detail, "; first vec4 %u: GPU %08X %08X %08X %08X, CPU %08X %08X %08X %08X", first,
                              g[0], g[1], g[2], g[3], e[0], e[1], e[2], e[3]);
            }
            std::fprintf(stderr, "ttt2: deko3d: self-test (g) probe with its buffers, %s: %u of %u vec4s differ%s\n", part.what,
                         differ, part.count, detail);
        }
        const uint32_t* e = probe_cpu_;
        std::fprintf(stderr, "ttt2: deko3d: self-test (g) CPU: vb[0] %08X %08X size %u stride %u, base vertex %u; "
                             "vertex 0 %08X %08X %08X %08X; VS bank 0 %08X %08X size %u; vs_cb[0] vec4 0 %08X %08X %08X %08X\n",
                     e[64 * 4], e[64 * 4 + 1], e[64 * 4 + 2], e[64 * 4 + 3], e[84 * 4], e[87 * 4], e[87 * 4 + 1], e[87 * 4 + 2],
                     e[87 * 4 + 3], e[0], e[1], e[2], e[91 * 4], e[91 * 4 + 1], e[91 * 4 + 2], e[91 * 4 + 3]);
    }
    if (replay_dumps_ < kMaxFrameDumps && any) {
        std::vector<DumpFile> files;
        char path[128];
        for (uint32_t i = 0; i < kReplays; ++i) {
            if (changed[i] == 0) continue;
            std::snprintf(path, sizeof path, "%s/%02u_replay_%s.bmp", kFramesDir, replay_dumps_, kFile[i]);
            files.push_back({path, make_bmp(rb + i * kImageBytes, kScreenWidth, kScreenHeight)});
        }
        const bool queued = write_files_async(std::move(files));
        std::fprintf(stderr, "ttt2: deko3d: self-test replay images %02u %s\n", replay_dumps_,
                     queued ? "queued for writing" : "NOT written (others still being written)");
        if (queued) ++replay_dumps_;
    }
    std::fflush(stderr);
}

void DkRenderer::swap() {
    const host::nx::RcScope rc_scope_(host::nx::kRcSwap); // S2-V
    diag_poll(); // F2.5n (for the next frame's draws)
    if (idx_cache_reset_needed_) {
        // S2-B: the slot being recorded (submitted later by present()) also has draws pointing into the cache:
        // submit and wait for it too, or the next frame overwrites indices the GPU has yet to read.
        wait_for(flush());
        dkQueueWaitIdle(queue_);
        std::fprintf(stderr, "ttt2: deko3d: index cache reset at frame %llu (%u KiB used, %zu entries)\n",
                     static_cast<unsigned long long>(frame_number_), idx_cache_used_ >> 10, idx_cache_.size());
        idx_cache_used_ = 0;
        idx_cache_.clear();
        idx_pages_.clear();
        idx_cache_reset_needed_ = false;
    }
    {
        auto& ds = host::nx::debug_state();
        state_cache_ = ds.state_cache.load(std::memory_order_relaxed);
        { // G153: live switches (debug menu; each change is logged there)
            const int fb = ds.feedback_copy.load(std::memory_order_relaxed);
            feedback_once_ = fb != 2;
            feedback_same_ps_ = fb == 1;
            blocks_from_targets_on_ = ds.blocks_from_targets.load(std::memory_order_relaxed);
            keep_gpu_tex_ = ds.keep_gpu_tex.load(std::memory_order_relaxed);
            depth_part_on_ = ds.depth_part.load(std::memory_order_relaxed);
            target_1d_ = ds.target_1d.load(std::memory_order_relaxed);
            skip_stream_out_ = ds.skip_stream_out.load(std::memory_order_relaxed);
            alpha_test8_ = ds.alpha_test8.load(std::memory_order_relaxed);
            skip_inert_ = ds.skip_inert.load(std::memory_order_relaxed);                             // G159 (C5)
            const bool next_lazy = ds.lazy_barrier.load(std::memory_order_relaxed);                  // G183 (G1)
            if (lazy_barrier_ && !next_lazy) {
                nx_barrier(cmd(), DkBarrier_Full, DkInvalidateFlags_Image);
            }
            lazy_barrier_ = next_lazy;
            gpu::set_fast_surface_copy(ds.fast_surface_copy.load(std::memory_order_relaxed));        // G159 (C1)
        }
        const int next_shadow = ds.shadow_mode.load(std::memory_order_relaxed);
        if (next_shadow != shadow_mode_) {
            shadow_mode_ = next_shadow;
            ++shadow_clear_gen_;
            shadow_blur_target_ = nullptr;
            shadow_blur_dim_ = 0;
        }
        const bool next_bloom = ds.bloom_enabled.load(std::memory_order_relaxed);
        if (next_bloom != bloom_enabled_) {
            bloom_enabled_ = next_bloom;
            bloom_cleared_ = false;
        }
        const float next_scale = host::nx::res_preset_scale(ds.res_preset.load(std::memory_order_relaxed));
        if (std::fabs(next_scale - res_scale_) > 0.001f) {
            ++shadow_clear_gen_;
            shadow_blur_target_ = nullptr;
            shadow_blur_dim_ = 0;
            bloom_cleared_ = false;
            // Wait for in-flight frames and cleanly evict old-scale targets + their texture alias descriptors
            // (matching evict_images() invariants so no stale target or dangling descriptor survives a res change).
            dkQueueWaitIdle(queue_);
            std::vector<const Target*> gone;
            for (auto& tp : targets_) {
                if (!tp->evicted && tp->mem.block != ~0u && std::fabs(tp->scale - next_scale) > 0.001f &&
                    (tp->height == 720 || tp->height == 368 || tp->height == 192)) {
                    free_image(tp->mem);
                    if (tp->fxaa_descriptor != 0) {
                        free_descriptor(tp->fxaa_descriptor);
                        tp->fxaa_descriptor = 0;
                    }
                    tp->evicted = true;
                    tp->written = tp->overwritten = 0;
                    if (scan_source_ == tp.get()) scan_source_ = nullptr;
                    if (shadow_blur_target_ == tp.get()) {
                        shadow_blur_target_ = nullptr;
                        shadow_blur_dim_ = 0;
                    }
                    gone.push_back(tp.get());
                }
            }
            if (!gone.empty()) {
                std::sort(gone.begin(), gone.end());
                const auto is_gone = [&](const Target* p) { return std::binary_search(gone.begin(), gone.end(), p); };
                for (auto& [key, tex] : textures_) {
                    for (size_t i = 0; i < tex->aliases.size();) {
                        if (is_gone(tex->aliases[i].target)) {
                            free_descriptor(tex->aliases[i].descriptor);
                            tex->aliases[i] = tex->aliases.back();
                            tex->aliases.pop_back();
                        } else {
                            ++i;
                        }
                    }
                    if (is_gone(tex->alias)) {
                        tex->alias = nullptr;
                        tex->alias_descriptor = 0;
                        tex->alias_format = DkImageFormat_None;
                    }
                    if (is_gone(tex->copied_from)) {
                        tex->copied_from = nullptr;
                        tex->copied_at = 0;
                    }
                }
            }
            invalidate_state();
            res_scale_ = next_scale;
        }
        if (timing_block_ != nullptr) timing_ = ds.gpu_timing.load(std::memory_order_relaxed);
        else ds.gpu_timing.store(false, std::memory_order_relaxed);
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - window_start_).count();
    const double hud_secs = std::chrono::duration<double>(now - hud_start_).count();
    if (hud_secs >= 0.5) {
        auto& ds = host::nx::debug_state();
        const uint64_t df = frames_ - hud_frames_;
        const uint64_t dd = draws_ - hud_draws_;
        const double drec = draw_seconds_ - hud_draw_secs_;
        ds.fps_x10.store(static_cast<uint32_t>((df / hud_secs) * 10.0 + 0.5), std::memory_order_relaxed);
        ds.draws_per_frame.store(df ? static_cast<uint32_t>(dd / df) : 0u, std::memory_order_relaxed);
        ds.rec_us_x10.store(df ? static_cast<uint32_t>((drec * 1e7) / df) : 0u, std::memory_order_relaxed);
        if (timing_ && df > 0 && timing_busy_ >= hud_busy_ticks_) {
            const uint64_t db = timing_busy_ - hud_busy_ticks_;
            const uint64_t di = timing_idle_ >= hud_idle_ticks_ ? (timing_idle_ - hud_idle_ticks_) : 0;
            // 614.4 MHz GPU timer ticks -> microseconds (ticks / 614.4)
            ds.gpu_busy_us.store(static_cast<uint32_t>(static_cast<double>(db) / (614.4 * df)), std::memory_order_relaxed);
            ds.gpu_idle_us.store(static_cast<uint32_t>(static_cast<double>(di) / (614.4 * df)), std::memory_order_relaxed);
        }
        hud_start_ = now;
        hud_frames_ = frames_;
        hud_draws_ = draws_;
        hud_draw_secs_ = draw_seconds_;
        hud_busy_ticks_ = timing_busy_;
        hud_idle_ticks_ = timing_idle_;
    }
    const bool heartbeat = seconds >= 10.0;
    if (heartbeat && gpu_check_) { // (first: F2.3c never got to them on the console)
        guest_check("vertex buffer 0", check_ranges_[0], 0);
        guest_check("VS constants 0", check_ranges_[1], 1);
        guest_check("static data", latte::abi::Buffer{0, deko_abi::kRegionMem2, kGuestCheckBytes, 0}, 2);
        std::fflush(stderr);
        self_test();
    }
    if (replay_done_) replay_report();
    if (swapchain_) present(heartbeat && gpu_check_);
    if (const uint32_t req = host::nx::g_dump_request.load(std::memory_order_relaxed); req != dump_seen_) {
        dump_seen_ = req;
        if (dump_on_) dump_targets(); // F2.5o (G132: only with TTT2_NX_DUMP=1)
        else std::fprintf(stderr, "ttt2: deko3d: dump (F2.5o) asked for and ignored (TTT2_NX_DUMP is off)\n");
    }
    {   // S2-R: this frame, from the end of the previous one
        const auto end = std::chrono::steady_clock::now();
        host::nx::ft(host::nx::kFtFrameEnd, static_cast<uint32_t>(frame_number_));
        const double rec = draw_seconds_ - ff_rec_prev_;
        ff_rec_prev_ = draw_seconds_;
        if (ff_last_end_ != std::chrono::steady_clock::time_point{}) {
            const double len = std::chrono::duration<double>(end - ff_last_end_).count();
            lf_over20_ += len > 0.020;
            lf_over34_ += len > 0.034;
            if (len > lf_s_) {
                lf_s_ = len;
                lf_rec_s_ = rec;
                lf_tex_s_ = ff_tex_s_;
                lf_shader_s_ = ff_shader_s_;
                lf_tex_loads_ = ff_tex_loads_;
                lf_shaders_ = ff_shaders_;
                lf_frame_ = frame_number_;
            }
        }
        // S2-V: where this frame's recording went, for frames over 25 ms (the first one has no length: not emitted)
        host::nx::rc_frame_end(ff_last_end_ != std::chrono::steady_clock::time_point{} &&
                               std::chrono::duration<double>(end - ff_last_end_).count() > 0.025);
        ff_last_end_ = end;
        ff_tex_s_ = ff_shader_s_ = 0;
        ff_tex_loads_ = ff_shaders_ = 0;
    }
    ++frames_;
    ++frame_number_;
    if (!compile_inflight_.empty()) collect_compiled(); // G207
    if (frame_number_ % kEvictCheckFrames == 0 && image_live_bytes_ > kImageBudget) { // F2.5s
        evict_images(kEvictAfterFrames, kImageBudget / 4 * 3);
    }
    // G218: the 10 s report only with TTT2_NX_STATS=1. Without it only the window restarts; its counters are plain
    // numbers read only here, so they may keep adding up.
    if (heartbeat && !host::nx::stats_log_enabled()) {
        window_start_ = now;
    } else if (heartbeat) {
        const double f = static_cast<double>(std::max<uint64_t>(frames_, 1));
        if (shadow_half_overwritten_ > 0) {
            std::fprintf(stderr, "ttt2: deko3d: Half-Rate shadow blur protected from cpu_wrote %llu times\n",
                         static_cast<unsigned long long>(shadow_half_overwritten_));
            shadow_half_overwritten_ = 0;
        }
        std::fprintf(stderr, "ttt2: gpu: %.1f frames/s, %.0f draws, %.0f clears, %.0f copies per frame\n", frames_ / seconds,
                     draws_ / f, clears_ / f, copies_ / f);
        { // S3-Y (G121): cpu_wrote on this thread in normal frames
            const CpuWroteStats w = take_cpu_wrote_stats();
            std::fprintf(stderr, "ttt2: deko3d: S3-Y: cpu wrote: %.3f ms per frame, %.1f ranges per frame (%.1f KiB), "
                                 "%.2f us per range, %.1f batches per frame\n",
                         w.seconds * 1e3 / f, w.ranges / f, w.bytes / 1024.0 / f,
                         w.ranges ? w.seconds * 1e6 / static_cast<double>(w.ranges) : 0.0, w.batches / f);
        }
        std::fprintf(stderr, "ttt2: deko3d: copy surface (F2.5m): %llu surface copies (%llu in memory, %llu skipped), %llu resolves\n",
                     static_cast<unsigned long long>(surface_copies_), static_cast<unsigned long long>(surface_copies_memory_),
                     static_cast<unsigned long long>(surface_copies_failed_), static_cast<unsigned long long>(resolves_));
        surface_copies_ = surface_copies_memory_ = surface_copies_failed_ = resolves_ = 0;
        { // G159 (C1): GX2CopySurface done by the CPU (the game's thread, or here for a source only in memory)
            gpu::CopySurfaceStats s{};
            gpu::copy_surface_stats(s);
            const gpu::CopySurfaceStats& p = copy_stats_prev_;
            auto ms = [&](int w) { return (s.ns[w] - p.ns[w]) / 1e6; };
            auto mib = [&](int w) { return (s.bytes[w] - p.bytes[w]) / 1048576.0; };
            const uint64_t c0 = s.calls[0] - p.calls[0], c1 = s.calls[1] - p.calls[1];
            if (c0 + c1 > 0 || s.check_diff != p.check_diff) {
                std::fprintf(stderr,
                             "ttt2: deko3d: copy surface on the CPU (G159 C1, %s): element by element %llu (%.2f MiB, %.1f ms), "
                             "by rows %llu (%.2f MiB, %.1f ms), went the old way %llu; check same %llu different %llu; "
                             "kinds lin->lin %llu lin->tiled %llu tiled->lin %llu tiled->tiled %llu other %llu\n",
                             host::nx::debug_state().fast_surface_copy.load(std::memory_order_relaxed) ? "rows" : "elements", static_cast<unsigned long long>(c0), mib(0), ms(0),
                             static_cast<unsigned long long>(c1), mib(1), ms(1),
                             static_cast<unsigned long long>(s.fallbacks - p.fallbacks),
                             static_cast<unsigned long long>(s.check_same - p.check_same),
                             static_cast<unsigned long long>(s.check_diff - p.check_diff),
                             static_cast<unsigned long long>(s.kinds[0][0] - p.kinds[0][0]),
                             static_cast<unsigned long long>(s.kinds[0][1] - p.kinds[0][1]),
                             static_cast<unsigned long long>(s.kinds[1][0] - p.kinds[1][0]),
                             static_cast<unsigned long long>(s.kinds[1][1] - p.kinds[1][1]),
                             static_cast<unsigned long long>((s.kinds[0][2] + s.kinds[1][2] + s.kinds[2][0] + s.kinds[2][1] +
                                                              s.kinds[2][2]) -
                                                             (p.kinds[0][2] + p.kinds[1][2] + p.kinds[2][0] + p.kinds[2][1] +
                                                              p.kinds[2][2])));
            }
            copy_stats_prev_ = s;
        }
        std::fprintf(stderr, "ttt2: deko3d: draws that write nothing (G159 C5): %.2f per frame, %.2f skipped (%s)\n",
                     inert_draws_ / f, inert_skipped_ / f, skip_inert_ ? "TTT2_NX_SKIP_INERT on" : "off");
        inert_draws_ = inert_skipped_ = 0;
        std::fprintf(stderr, "ttt2: deko3d: convert depth (F2.5n): %.2f calls per frame: %.2f copied, %.2f without a source "
                             "target, %.2f onto itself or no destination, %.2f empty\n",
                     conv_calls_ / f, conv_copied_ / f, conv_no_source_ / f, conv_same_ / f, conv_empty_ / f);
        conv_calls_ = conv_copied_ = conv_no_source_ = conv_same_ = conv_empty_ = 0;
        std::fprintf(stderr, "ttt2: deko3d: depth read as a smaller texture (G147 b): %.2f binds, %.2f copies per frame\n",
                     depth_part_binds_ / f, depth_part_copies_ / f);
        depth_part_binds_ = depth_part_copies_ = 0;
        if (diag_category_ != 0) {
            std::fprintf(stderr, "ttt2: deko3d: diag (F2.5n): category %u, PS index %u: %.1f draws in the category per frame, "
                                 "%.1f skipped, %.1f read memory; %zu PS in the category\n",
                         diag_category_, diag_index_, diag_in_category_ / f, diag_skipped_ / f, diag_memory_draws_ / f,
                         diag_keys_.size());
            char line[1024];
            int n = 0;
            for (size_t i = 0; i < diag_key_draws_.size() && n < 900; ++i) {
                n += std::snprintf(line + n, sizeof line - n, " #%zu %.1f", i + 1, diag_key_draws_[i] / f);
                diag_key_draws_[i] = 0;
            }
            if (n) std::fprintf(stderr, "ttt2: deko3d: diag (F2.5n): draws per frame by PS:%s\n", line);
            if (diag_category_ == 7) {
                std::fprintf(stderr, "ttt2: deko3d: diag (F2.5p): variant %u: %.1f draws per frame ran a variant\n",
                             diag_index_, variant_draws_ / f);
            }
        }
        variant_draws_ = 0;
        diag_in_category_ = diag_skipped_ = diag_memory_draws_ = 0;
        std::fprintf(stderr, "ttt2: deko3d: %.0f drawn, %.0f skipped (shader not compiled), %.0f skipped (other) per frame; "
                             "%.2f ms per frame recording draws (%.1f us each); %zu shaders loaded, %llu missing; "
                             "idx cache %.0f hit / %.0f miss / %.0f dyn per frame (%u KiB)\n",
                     drawn_ / f, skipped_shader_ / f, skipped_other_ / f, draw_seconds_ * 1e3 / f,
                     drawn_ ? draw_seconds_ * 1e6 / drawn_ : 0.0, modules_.size(), static_cast<unsigned long long>(missing_shaders_),
                     idx_hits_ / f, idx_misses_ / f, idx_dynamic_ / f, idx_cache_used_ >> 10);
        idx_hits_ = idx_misses_ = idx_dynamic_ = 0;
        if (compiled_here_ || compile_failed_ || !compile_inflight_.empty()) {
            std::fprintf(stderr, "ttt2: deko3d: G204: %llu shaders compiled on the console since start-up (%.0f ms in all, longest "
                                 "%.0f ms), %llu not compiled (draws skipped); %llu loaded from shaders-local/; G207: %zu "
                                 "compiling now, %llu draws skipped while compiling since start-up\n",
                         static_cast<unsigned long long>(compiled_here_), compile_ms_, compile_max_ms_,
                         static_cast<unsigned long long>(compile_failed_), static_cast<unsigned long long>(local_loaded_),
                         compile_inflight_.size(), static_cast<unsigned long long>(compile_skipped_draws_));
        }
        std::fprintf(stderr, "ttt2: deko3d: S2-S: %llu translations saved (same programs; other unsampled texture slots or VS out ids), "
                             "%zu programs, %zu masked keys%s; checked %llu, bad %llu\n",
                     static_cast<unsigned long long>(masked_hits_), shader_tex_masks_.size(), shaders_masked_.size(),
                     shader_check_ ? " (SHADERCHECK on)" : "", static_cast<unsigned long long>(masked_checked_),
                     static_cast<unsigned long long>(masked_bad_));
        flush_persist();
        flush_records(); // B1
        if (tf_n_[0] + tf_n_[1] != 0) {
            auto rate = [](uint64_t b, double sec) { return sec > 0 ? b / 1048576.0 / sec : 0.0; };
            std::fprintf(stderr, "ttt2: deko3d: S2-U: texture loads (mode %u): old %llu (hash %.2f MiB %.2f ms = %.0f MiB/s, load %.2f MiB "
                                 "%.2f ms = %.0f MiB/s), fast %llu (hash %.2f MiB %.2f ms = %.0f MiB/s, load %.2f MiB %.2f ms = %.0f MiB/s); "
                                 "checked %llu, bad %llu\n",
                         texfast_mode_, (unsigned long long)tf_n_[0], tf_hash_bytes_[0] / 1048576.0, tf_hash_s_[0] * 1e3,
                         rate(tf_hash_bytes_[0], tf_hash_s_[0]), tf_load_bytes_[0] / 1048576.0, tf_load_s_[0] * 1e3,
                         rate(tf_load_bytes_[0], tf_load_s_[0]), (unsigned long long)tf_n_[1], tf_hash_bytes_[1] / 1048576.0,
                         tf_hash_s_[1] * 1e3, rate(tf_hash_bytes_[1], tf_hash_s_[1]), tf_load_bytes_[1] / 1048576.0,
                         tf_load_s_[1] * 1e3, rate(tf_load_bytes_[1], tf_load_s_[1]), (unsigned long long)tf_checked_,
                         (unsigned long long)tf_bad_);
        }
        if (td_n_[0] + td_n_[1] != 0) {
            auto rate = [](uint64_t b, double sec) { return sec > 0 ? b / 1048576.0 / sec : 0.0; };
            for (int k = 0; k < 2; ++k) {
                const double all = td_prep_s_[k] + td_detile_s_[k] + td_copy_s_[k];
                std::fprintf(stderr, "ttt2: deko3d: S2-W: texture levels (mode %u) %s: %llu textures, %llu levels, %.2f MiB; setup %.2f ms "
                                     "(%.1f us/level), detile %.2f ms, memcpy %.2f ms; all %.2f ms = %.0f MiB/s\n",
                             texdirect_mode_, k ? "direct" : "scratch", (unsigned long long)td_n_[k], (unsigned long long)td_levels_[k],
                             td_bytes_[k] / 1048576.0, td_prep_s_[k] * 1e3, td_levels_[k] ? td_prep_s_[k] * 1e6 / td_levels_[k] : 0.0,
                             td_detile_s_[k] * 1e3, td_copy_s_[k] * 1e3, all * 1e3, rate(td_bytes_[k], all));
            }
            uint64_t ph = 0, pm = 0;
            bool pon = false;
            detile_pattern_stats(ph, pm, pon);
            std::fprintf(stderr, "ttt2: deko3d: S2-Y: micro tile patterns %s: %llu from the cache, %llu computed\n",
                         pon ? "cached" : "not cached (TTT2_NX_DETILE_CACHE=0)", (unsigned long long)ph, (unsigned long long)pm);
            uint64_t wl[3], wb[3], wn[3], wm[32];
            detile_way_stats(wl, wb, wn, wm);
            static const char* const kWayNames[3] = {"pattern", "linear", "per element"};
            for (int k = 0; k < 3; ++k)
                std::fprintf(stderr, "ttt2: deko3d: S2-Y: detile %s: %llu levels, %.2f MiB, %.2f ms (%.1f us/level) = %.0f MiB/s\n",
                             kWayNames[k], (unsigned long long)wl[k], wb[k] / 1048576.0, wn[k] / 1e6,
                             wl[k] ? wn[k] / 1e3 / wl[k] : 0.0, wn[k] ? wb[k] / 1048576.0 / (wn[k] / 1e9) : 0.0);
            std::string modes;
            for (int m = 0; m < 32; ++m)
                if (wm[m]) modes += " " + std::to_string(m) + ":" + std::to_string(wm[m]);
            std::fprintf(stderr, "ttt2: deko3d: S2-Y: per element levels by tile mode:%s\n", modes.empty() ? " none" : modes.c_str());
            uint64_t bl = 0, bf = 0;
            bool bon = false;
            detile_base_stats(bl, bf, bon);
            std::fprintf(stderr, "ttt2: deko3d: S2-Z: micro tile addresses %s: %llu levels, %llu failed the address library check\n",
                         bon ? "computed here" : "from the address library (TTT2_NX_DETILE_BASE=0)", (unsigned long long)bl,
                         (unsigned long long)bf);
        }
        std::fprintf(stderr, "ttt2: deko3d: S2-T: SD translations: %zu read at start%s, %llu hits (%llu modules loaded from them), "
                             "%llu not in shaders.dkc (translated), %llu written; checked %llu, bad %llu\n",
                     persist_read_, persist_fresh_ ? " (new file)" : "", (unsigned long long)persist_hits_,
                     (unsigned long long)persist_loads_, (unsigned long long)persist_fallbacks_, (unsigned long long)persist_written_,
                     (unsigned long long)persist_checked_, (unsigned long long)persist_bad_);
        std::fprintf(stderr, "ttt2: deko3d: G197: programs written over: %llu decoded again, %llu unchanged (%zu kept)\n",
                     (unsigned long long)programs_redecoded_, (unsigned long long)programs_rehashed_same_, programs_.size());
        if (rec_mode_ != 0) {
            std::fprintf(stderr, "ttt2: deko3d: B1: shader records (mode %u): %llu written, %llu programs, %llu not kept "
                                 "(program changed or not mapped)\n",
                         rec_mode_, (unsigned long long)rec_written_, (unsigned long long)rec_programs_written_,
                         (unsigned long long)rec_failed_);
        }
        { // S3-Y (G121): the heap grows ~60-80 MiB per stage outside the images; what the renderer keeps, by count
            size_t aliases = 0, pages = 0, at = 0;
            for (const auto& [k, t] : textures_) aliases += t->aliases.size();
            for (const auto& [k, v] : texture_pages_) pages += v.size();
            for (const auto& [k, v] : targets_at_) at += v.size();
            std::fprintf(stderr,
                         "ttt2: deko3d: S3-Y: sizes: textures %zu (aliases %zu, page refs %zu in %zu pages), samplers %zu, "
                         "targets %zu (refs %zu), image blocks %zu, programs %zu, shaders %zu, modules %zu, masked %zu, "
                         "tex masks %zu, first env %zu, variants %zu, persist %zu, idx cache %zu, timing sums %zu pairs %zu, "
                         "write-backs %zu, scratch %zu KiB\n",
                         textures_.size(), aliases, pages, texture_pages_.size(), samplers_.size(), targets_.size(), at,
                         image_blocks_.size(), programs_.size(), shaders_.size(), modules_.size(), shaders_masked_.size(),
                         shader_tex_masks_.size(), first_env_.size(), variants_.size(), persist_.size(), idx_cache_.size(),
                         timing_sums_.size(), timing_pairs_.size(), write_backs_.size(), scratch_.capacity() / 1024);
        }
        { // S3-Y c (build 2): the same, in heap KiB (approximate: libstdc++ nodes + bucket arrays + malloc headers). In G125
          // the heap in use minus the image blocks grew only 1864 -> 1888 MiB in an Arcade: the +483 MiB were the blocks.
            constexpr size_t kMalloc = 16; // newlib chunk header + rounding, per allocation (approx.)
            auto map_b = [](const auto& m) {
                using M = std::decay_t<decltype(m)>;
                return m.bucket_count() * sizeof(void*) + m.size() * (sizeof(typename M::value_type) + 2 * sizeof(void*) + kMalloc);
            };
            auto vec_b = [](const auto& v) {
                return v.capacity() ? v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type) + kMalloc : size_t{0};
            };
            auto vecs_b = [&](const auto& m) { // a map of vectors
                size_t b = map_b(m);
                for (const auto& [k, v] : m) b += vec_b(v);
                return b;
            };
            size_t tex = map_b(textures_);
            for (const auto& [k, t] : textures_) tex += sizeof(Texture) + kMalloc + vec_b(t->aliases);
            size_t tgt = vec_b(targets_) + targets_.size() * (sizeof(Target) + kMalloc) + vecs_b(targets_at_) + vecs_b(target_pages_);
            size_t prog = map_b(programs_), prog_n = 0;
            for (const auto& [k, e] : programs_) {
                const latte::Program& p = e.program;
                prog_n += vec_b(p.cf) + vec_b(p.subroutines) + vec_b(p.alu_clauses) + vec_b(p.tex_clauses) + vec_b(p.vtx_clauses);
                for (const auto& c : p.alu_clauses) prog_n += vec_b(c);
                for (const auto& c : p.tex_clauses) prog_n += vec_b(c);
                for (const auto& c : p.vtx_clauses) prog_n += vec_b(c);
            }
            prog += prog_n;
            size_t mod = map_b(modules_), glsl = 0;
            for (const auto& [k, s] : modules_) {
                mod += sizeof(Shader) + kMalloc;
                if (s->info.glsl.capacity() > 15) glsl += s->info.glsl.capacity() + 1 + kMalloc;
            }
            mod += glsl;
            size_t var = map_b(variants_);
            for (const auto& [k, v] : variants_)
                if (v) var += sizeof(Variant) + kMalloc + vec_b(v->control);
            const size_t sh = map_b(shaders_) + map_b(shaders_masked_) + map_b(shader_tex_masks_) + map_b(first_env_);
            const size_t pers = map_b(persist_) + vec_b(persist_pending_);
            const size_t idx = map_b(idx_cache_) + vecs_b(idx_pages_);
            const size_t other = map_b(samplers_) + map_b(timing_sums_) + map_b(timing_pairs_) + vec_b(scratch_) +
                                 vec_b(free_descriptors_) + vec_b(dkc_index_);
            size_t blocks_meta = vec_b(image_blocks_);
            for (const auto& b : image_blocks_) blocks_meta += b.free.size() * (sizeof(std::pair<const uint32_t, uint32_t>) + 32 + kMalloc);
            const size_t pages = vecs_b(texture_pages_);
            const size_t all = tex + pages + tgt + prog + mod + var + sh + pers + idx + other + blocks_meta;
            std::fprintf(stderr,
                         "ttt2: deko3d: S3-Y: KiB: textures %zu, texture pages %zu, targets %zu, programs %zu (decoded %zu), "
                         "modules %zu (glsl %zu), variants %zu, shader maps %zu, persist %zu, idx cache %zu, other %zu, "
                         "block lists %zu; all %zu KiB (fixed: shaders.dkc %zu KiB); image blocks %llu MiB (%zu blocks, %llu MiB "
                         "in images)\n",
                         tex >> 10, pages >> 10, tgt >> 10, prog >> 10, prog_n >> 10, mod >> 10, glsl >> 10, var >> 10, sh >> 10,
                         pers >> 10, idx >> 10, other >> 10, blocks_meta >> 10, all >> 10, dkc_.capacity() >> 10,
                         static_cast<unsigned long long>(image_bytes_ >> 20), image_blocks_.size(),
                         static_cast<unsigned long long>(image_live_bytes_ >> 20));
        }
        if (shader_check_) {
            std::fprintf(stderr, "ttt2: deko3d: S2-S: %llu translations to a loaded module; differing from the first: uregs %llu, "
                                 "tex sampled %llu, tex unsampled %llu, vs_out %llu, ps_in %llu, vtx_sem %llu, clip/psize %llu, "
                                 "streamout %llu, ps_pos/pgen %llu, front %llu, cb_mask %llu, color_kind %llu, multiwrite %llu, "
                                 "alpha %llu, look %llu, sprite %llu\n", static_cast<unsigned long long>(reused_),
                         (unsigned long long)env_diff_[0], (unsigned long long)env_diff_[1], (unsigned long long)env_diff_[2],
                         (unsigned long long)env_diff_[3], (unsigned long long)env_diff_[4], (unsigned long long)env_diff_[5],
                         (unsigned long long)env_diff_[6], (unsigned long long)env_diff_[7], (unsigned long long)env_diff_[8],
                         (unsigned long long)env_diff_[9], (unsigned long long)env_diff_[10], (unsigned long long)env_diff_[11],
                         (unsigned long long)env_diff_[12], (unsigned long long)env_diff_[13], (unsigned long long)env_diff_[14],
                         (unsigned long long)env_diff_[15]);
        }
        std::fprintf(stderr, "ttt2: deko3d: %llu shaders read uniform blocks as uniform buffers, %llu fell back to storage\n",
                     static_cast<unsigned long long>(ubo_shaders_), static_cast<unsigned long long>(ubo_fallbacks_));
        std::fprintf(stderr, "ttt2: deko3d: %.1f submissions per frame, %.1f us each, %.2f ms per frame waiting for a slot; "
                             "%zu targets, %llu MiB of images, %.1f scan copies per frame\n",
                     flushes_ / f, flushes_ ? flush_seconds_ * 1e6 / flushes_ : 0.0, slot_wait_seconds_ * 1e3 / f,
                     targets_.size(), static_cast<unsigned long long>(image_bytes_ >> 20), scan_copies_ / f);
        std::fprintf(stderr, "ttt2: deko3d: S3-AC: %.2f flushes per frame had nothing recorded (%s)\n", empty_flushes_ / f,
                     skip_empty_flush_ ? "skipped" : "submitted: TTT2_NX_SKIP_EMPTY_FLUSH=0");
        empty_flushes_ = 0;
        size_t evicted_now = 0;
        for (const auto& t : targets_) evicted_now += t->evicted;
        std::fprintf(stderr, "ttt2: deko3d: images (F2.5s): %llu MiB in use, %zu targets evicted now; evicted %llu targets and "
                             "%llu textures (%llu MiB), %llu urgent, %llu blocks freed; %u image descriptors (%zu free)\n",
                     static_cast<unsigned long long>(image_live_bytes_ >> 20), evicted_now,
                     static_cast<unsigned long long>(evicted_targets_), static_cast<unsigned long long>(evicted_textures_),
                     static_cast<unsigned long long>(evicted_bytes_ >> 20), static_cast<unsigned long long>(evictions_urgent_),
                     static_cast<unsigned long long>(freed_blocks_), image_descriptors_, free_descriptors_.size());
        evicted_targets_ = evicted_textures_ = evicted_bytes_ = evictions_urgent_ = freed_blocks_ = 0;
        if (keep_gpu_tex_) { // b10 (G142)
            size_t made = 0, orphans = 0;
            for (const auto& [key, tex] : textures_) {
                made += tex->gpu_made;
                orphans += tex->gpu_made && tex->gpu_orphan;
            }
            std::fprintf(stderr,
                         "ttt2: deko3d: GPU-made textures (b10): %zu live, %zu without their target; since last line %llu "
                         "orphaned, %llu binds kept, %llu memory checks, %llu reloaded (memory changed)\n",
                         made, orphans, static_cast<unsigned long long>(gpu_orphaned_),
                         static_cast<unsigned long long>(gpu_kept_binds_), static_cast<unsigned long long>(gpu_kept_checks_),
                         static_cast<unsigned long long>(gpu_changed_));
            gpu_orphaned_ = gpu_kept_binds_ = gpu_kept_checks_ = gpu_changed_ = 0;
        }
        if (swapchain_) {
            std::fprintf(stderr, "ttt2: deko3d: presented %llu frames; acquire %.2f ms, present %.2f ms per frame\n",
                         static_cast<unsigned long long>(presented_), acquire_seconds_ * 1e3 / f, present_seconds_ * 1e3 / f);
        }
        std::fprintf(stderr, "ttt2: deko3d: textures: %zu known, %.1f bound per frame (%.1f from targets in place, %.2f copied "
                             "from targets, %llu compressed ones copied from targets, %.1f grey); %llu loaded (%.1f MiB, %.1f "
                             "ms), %llu checked (%.1f ms); %.1f barriers per frame; %u image and %u sampler descriptors\n",
                     textures_.size(), tex_bound_ / f, tex_aliases_ / f, tex_copies_ / f,
                     static_cast<unsigned long long>(tex_block_copies_), tex_null_ / f,
                     static_cast<unsigned long long>(tex_loads_), tex_load_bytes_ / 1048576.0, tex_load_seconds_ * 1e3,
                     static_cast<unsigned long long>(tex_checks_), tex_check_seconds_ * 1e3, tex_barriers_ / f,
                     image_descriptors_, sampler_descriptors_);
        std::fprintf(stderr, "ttt2: deko3d: feedback copies (build 6): %.2f per frame skipped (target read by its own draws, "
                             "already copied this frame)\n", feedback_skips_ / f);
        feedback_skips_ = 0;
        if (depth_noop_) { // G157
            std::fprintf(stderr, "ttt2: deko3d: depth test ALWAYS without writes turned off (G157): %.1f draws per frame\n",
                         depth_noop_draws_ / f);
            depth_noop_draws_ = 0;
        }
        if (barrier_count_) { // G157
            char sites[256];
            size_t at = 0;
            sites[0] = 0;
            for (BarrierSite& site : barrier_sites_) {
                if (site.line == 0) break;
                if (site.count != 0 && at < sizeof sites) {
                    const int n = std::snprintf(sites + at, sizeof sites - at, " %u:%.2f", site.line, site.count / f);
                    if (n > 0) at += static_cast<size_t>(n);
                }
                site.count = 0;
            }
            std::fprintf(stderr, "ttt2: deko3d: barriers per frame (G157, TTT2_NX_BARRIER_COUNT): %.2f full, %.2f fragments, "
                                 "%.2f other; full by renderer.cpp line:%s\n",
                         barriers_full_ / f, barriers_fragments_ / f, barriers_other_ / f, sites);
        }
        barriers_full_ = barriers_fragments_ = barriers_other_ = 0;
        tex_bound_ = tex_aliases_ = tex_copies_ = tex_null_ = tex_loads_ = tex_load_bytes_ = tex_checks_ = tex_barriers_ = 0;
        std::fprintf(stderr, "ttt2: deko3d: %.2f textures per frame changed descriptor or source since their last bind (F2.5d); "
                             "%llu with levels or a base level copied from targets (F2.5h)\n",
                     tex_flips_ / f, static_cast<unsigned long long>(tex_level_copies_));
        tex_block_copies_ = tex_flips_ = tex_level_copies_ = 0;
        if (write_back_on_) {
            std::lock_guard lock(write_back_mutex_);
            std::fprintf(stderr, "ttt2: deko3d: write-back (F2.5j): %.2f copied, %.2f written to guest memory, %.2f skipped (no "
                                 "staging buffer) per frame; %zu pending\n",
                         write_backs_copied_ / f, write_backs_done_ / f, write_backs_skipped_ / f, write_backs_.size());
            write_backs_copied_ = write_backs_done_ = write_backs_skipped_ = 0;
        }
        tex_load_seconds_ = tex_check_seconds_ = 0;
        if (kick_draws_) std::fprintf(stderr, "ttt2: deko3d: %.1f extra submissions per frame (every %u draws)\n", kicks_ / f, kick_draws_);
        kicks_ = 0;
        if (timing_) timing_report(f, seconds);
        std::fprintf(stderr, "ttt2: deko3d: longest frame (S2-R): %.2f ms (frame %llu): rec %.2f ms, %u textures loaded and "
                             "checks %.2f ms, %u shaders looked up %.2f ms; %u frames over 20 ms, %u over 34 ms\n",
                     lf_s_ * 1e3, static_cast<unsigned long long>(lf_frame_), lf_rec_s_ * 1e3, lf_tex_loads_, lf_tex_s_ * 1e3,
                     lf_shaders_, lf_shader_s_ * 1e3, lf_over20_, lf_over34_);
        lf_s_ = lf_rec_s_ = lf_tex_s_ = lf_shader_s_ = 0;
        lf_tex_loads_ = lf_shaders_ = lf_over20_ = lf_over34_ = 0;
        acquire_seconds_ = present_seconds_ = draw_seconds_ = 0;
        ff_rec_prev_ = 0;
        window_start_ = now;
        frames_ = draws_ = drawn_ = clears_ = copies_ = flushes_ = scan_copies_ = skipped_shader_ = skipped_other_ = 0;
        flush_seconds_ = slot_wait_seconds_ = 0;
        hud_start_ = now;
        hud_frames_ = hud_draws_ = 0;
        hud_draw_secs_ = 0.0;
        hud_busy_ticks_ = hud_idle_ticks_ = 0;
    }
}

void ring_dump_of(void* renderer) { static_cast<DkRenderer*>(renderer)->ring_dump(); }

} // namespace

std::unique_ptr<Backend> make_deko3d_backend() { return std::make_unique<DkRenderer>(); }

} // namespace cafe::gpu
