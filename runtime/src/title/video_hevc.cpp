// G209 (V1): the title's MPEG-1 movie decoder (CRI Mana 1.57 / criVmpv 3.38 / CRI MPV 2.085), traced.
//
// sub_090DD9E8 decodes one picture in criVmpv (MPV_SearchDelim, crivmpv_DecodeOnePictureInPool, MPV_DecodeFrm);
// sub_090DD6D8 is its call of MPV_DecodeFrm: r3 the criVmpv handle, r4 -> {data, size} (the picture's bytes, from
// the stream's ring buffer), r5 -> {data, size} or null (the rest of them when the ring wraps), r6 -> the bytes
// consumed (out), r7. The decoder is an object reached from *(r3 + 84) whose method at vtable + 36 decodes.
//
// [dev] TTT2_NX_VIDEO_TRACE=1 logs the calls (the first 60, then one in 300) and the handle's words once, so that
// the picture's frame buffers (Y, U, V and their pitch) can be found against TTT2_NX_TEX_REPORTS=1's textures.

#include "cafe/ppc_ops.h"
#include "cafe/runtime.h"
#include "host/switch/nx_video.h"
#include "host/switch/stats_log.h" // G218
#include "title/hevc_movies.h"

#include <cstdint>
#include <algorithm>
#include <chrono>
#include <malloc.h>
#include <map>
#include <mutex>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

bool video_trace() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_VIDEO_TRACE");
        return v != nullptr && std::strcmp(v, "0") != 0;
    }();
    return on;
}

void dump_words(uint8_t* base, const char* what, uint32_t at, uint32_t words) {
    if (at < 0x10000000u || at >= 0xF0000000u) return;
    for (uint32_t i = 0; i < words; i += 8) {
        std::fprintf(stderr, "ttt2: video: %s %08X+%03X:", what, at, i * 4);
        for (uint32_t k = 0; k < 8 && i + k < words; ++k)
            std::fprintf(stderr, " %08X", ::cafe::ppc::ld32(base, at + (i + k) * 4));
        std::fprintf(stderr, "\n");
    }
}

// Discovery (V1): every word that looks like a guest address in the handle, its +420 object and the decoder
// object (and one level deeper, the first 0x100 bytes of what they point to), with a checksum of 64 samples 8 KiB
// apart from it (the first 8 KiB skipped: small structs change all the time). Those whose samples change across
// MPV_DecodeFrm are where the picture was written.
struct Candidate {
    uint32_t where;  // the struct the word is in
    uint32_t offset; // its offset there
    uint32_t level;  // 0: in the struct, 1: in what a word of it points to
    uint32_t address;
    uint64_t sum;
};

bool plausible(uint32_t a) { return a >= 0x10000000u && a < 0x60000000u && (a & 3) == 0; }

uint64_t sample(uint8_t* base, uint32_t a) {
    if (!::cafe::guest_memory_committed(a, 64 * 0x2000)) return 0;
    uint64_t sum = 0;
    for (uint32_t k = 1; k < 64; ++k) sum = sum * 1000003u + ::cafe::ppc::ld32(base, a + k * 0x2000) + ::cafe::ppc::ld32(base, a + k * 0x2000 + 0x40);
    return sum;
}

void collect(uint8_t* base, std::vector<Candidate>& out, uint32_t where, uint32_t bytes, uint32_t level) {
    if (!plausible(where) || !::cafe::guest_memory_committed(where, bytes)) return;
    for (uint32_t off = 0; off < bytes; off += 4) {
        const uint32_t a = ::cafe::ppc::ld32(base, where + off);
        if (!plausible(a)) continue;
        bool seen = false;
        for (const Candidate& c : out) seen |= c.address == a;
        if (!seen && out.size() < 4000) out.push_back({where, off, level, a, sample(base, a)});
        if (level == 0) collect(base, out, a, 0x100, 1);
    }
}

// G209: the H.265 side. A picture of a converted movie carries a tag right after its first slice start code
// (00 00 01 01); its pixels come from the H.265 frame of that display index. The decoder runs in display order;
// MPEG-1 asks in coded order (I P B B ...), so the last pictures decoded are kept.
struct Cached {
    uint32_t index = UINT32_MAX;
    int width = 0, height = 0;
    std::vector<uint8_t> y, u, v; // planar 4:2:0, pitch = width (y) and width / 2 (u, v)
};

struct Player {
    std::shared_ptr<const ::cafe::title::hevc::Movie> movie;
    std::unique_ptr<::cafe::host::nx::video::Decoder> decoder;
    uint32_t next = 0; // the next frame the decoder would give
    Cached cache[8];
    uint32_t slot = 0;
    std::vector<uint8_t> frame;
    ::cafe::title::hevc::FrameReader reader; // G214b
    std::chrono::steady_clock::time_point last_use{};
};

// The tag in the picture's bytes (two pieces when the ring wraps); false if none.
bool find_tag(uint8_t* base, uint32_t data, uint32_t size, uint32_t data2, uint32_t size2, uint32_t& movie,
              uint32_t& index) {
    uint8_t head[4096 + 16];
    uint32_t n = 0;
    for (uint32_t i = 0; i < size && n < sizeof head; ++i) head[n++] = PPC_LOAD_U8(data + i);
    for (uint32_t i = 0; i < size2 && n < sizeof head; ++i) head[n++] = PPC_LOAD_U8(data2 + i);
    for (uint32_t i = 0; i + 4 + ::cafe::title::hevc::kTagBytes <= n; ++i)
        if (head[i] == 0 && head[i + 1] == 0 && head[i + 2] == 1 && head[i + 3] == 1)
            return ::cafe::title::hevc::parse_tag(head + i + 4, movie, index);
    return false;
}

// G214a: the time read_frame takes (opening the .hevc, reading the frame, closing it), over every player, logged
// every 600 frames and when a movie opens; to compare with G214b's descriptor kept open.
struct ReadStats {
    uint64_t reads = 0, ns = 0, max_ns = 0;
    void count(std::chrono::steady_clock::duration d) {
        const uint64_t t = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
        ++reads;
        ns += t;
        if (t > max_ns) max_ns = t;
        if (reads % 600 == 0 && ::cafe::host::nx::stats_log_enabled()) report("so far");
    }
    void report(const char* when) const {
        if (!reads) return;
        std::fprintf(stderr, "ttt2: video: G214a: frame reads %s: %llu, %.3f ms each, max %.2f ms\n", when,
                     static_cast<unsigned long long>(reads), ns / 1e6 / double(reads), max_ns / 1e6);
    }
};
ReadStats g_reads; // under hevc_picture's mutex

bool video_direct_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_VIDEO_DIRECT");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline void deinterleave_nv12_row(const uint8_t* src_uv, uint8_t* dst_u, uint8_t* dst_v, int cw) {
    int x = 0;
#if defined(__aarch64__)
    for (; x + 16 <= cw; x += 16) {
        const uint8x16x2_t uv = vld2q_u8(src_uv + 2 * x);
        vst1q_u8(dst_u + x, uv.val[0]);
        vst1q_u8(dst_v + x, uv.val[1]);
    }
#endif
    for (; x < cw; ++x) {
        dst_u[x] = src_uv[2 * x];
        dst_v[x] = src_uv[2 * x + 1];
    }
}

inline void copy_picture_to_guest(const ::cafe::host::nx::video::Picture& pic, uint8_t* base, uint32_t y, uint32_t cb,
                                  uint32_t cr, uint32_t pitch, uint32_t cpitch, int w, int h) {
    for (int r = 0; r < h; ++r) {
        std::memcpy(base + y + size_t(r) * pitch, pic.y + size_t(r) * pic.y_pitch, w);
    }
    const int cw = w / 2;
    const int ch = h / 2;
    for (int r = 0; r < ch; ++r) {
        const uint8_t* src_u = pic.u + size_t(r) * pic.uv_pitch;
        uint8_t* dst_u = base + cb + size_t(r) * cpitch;
        uint8_t* dst_v = base + cr + size_t(r) * cpitch;
        if (pic.nv12) {
            deinterleave_nv12_row(src_u, dst_u, dst_v, cw);
        } else {
            std::memcpy(dst_u, src_u, cw);
            std::memcpy(dst_v, pic.v + size_t(r) * pic.uv_pitch, cw);
        }
    }
}

const Cached* picture(Player& p, uint32_t index) {
    for (const Cached& c : p.cache)
        if (c.index == index) return &c;
    const auto& frames = p.movie->frames;
    if (index >= frames.size()) return nullptr;
    if (index < p.next || index > p.next + 120) { // back, or far ahead: from the keyframe before it
        uint32_t k = index;
        while (k > 0 && !frames[k].keyframe) --k;
        p.decoder->flush();
        p.next = k;
    }
    while (p.next <= index) {
        const uint32_t i = p.next++;
        const auto t0 = std::chrono::steady_clock::now();
        const bool read = p.reader.read(*p.movie, i, p.frame);
        g_reads.count(std::chrono::steady_clock::now() - t0);
        if (!read) return nullptr;
        ::cafe::host::nx::video::Picture pic;
        if (!p.decoder->decode(p.frame.data(), static_cast<int>(p.frame.size()), pic)) continue;
        Cached& c = p.cache[p.slot++ % 8];
        c.index = i;
        c.width = pic.width;
        c.height = pic.height;
        const int cw = pic.width / 2, ch = pic.height / 2;
        c.y.resize(size_t(pic.width) * pic.height);
        c.u.resize(size_t(cw) * ch);
        c.v.resize(size_t(cw) * ch);
        for (int r = 0; r < pic.height; ++r)
            std::memcpy(&c.y[size_t(r) * pic.width], pic.y + size_t(r) * pic.y_pitch, pic.width);
        for (int r = 0; r < ch; ++r) {
            const uint8_t* src_u = pic.u + size_t(r) * pic.uv_pitch;
            if (pic.nv12) {
                deinterleave_nv12_row(src_u, &c.u[size_t(r) * cw], &c.v[size_t(r) * cw], cw);
            } else {
                std::memcpy(&c.u[size_t(r) * cw], src_u, cw);
                std::memcpy(&c.v[size_t(r) * cw], pic.v + size_t(r) * pic.uv_pitch, cw);
            }
        }
    }
    for (const Cached& c : p.cache)
        if (c.index == index) return &c;
    return nullptr;
}

// G209 (tanda g209, console): MPV_DecodeFrm gets the picture's bytes from its first slice start code on (the
// picture header was read before), and writes the picture into one of the frames the handle names before the call:
// each frame is {Cb, Cr, Y, pitch word} (Y 0xE1000 bytes, Cb right after it, Cr 0x43800 after Cb; low half of the
// pitch word = 0x500, the Y pitch; chroma pitch half of it). I and P pictures go to the frame at handle + 0x68, B
// pictures to the one at + 0x78 (+ 0x58 is the older reference). Width and height at handle + 0x1C / + 0x20.
constexpr uint32_t kFrameIP = 0x68, kFrameB = 0x78, kWidth = 0x1C, kHeight = 0x20;

std::map<uint32_t, Player>& players() { // by criVmpv handle (the title has a few players)
    static std::map<uint32_t, Player> p;
    return p;
}

bool hevc_disabled() {
    static const bool off = std::getenv("TTT2_NX_HEVC_OFF") != nullptr; // [dev]: tagged pictures left to MPV
    return off;
}

// True when the picture was a tagged one and its H.265 pixels were written (MPV must not run on it).
bool hevc_picture(uint8_t* base, uint32_t handle, uint32_t data, uint32_t size, uint32_t data2, uint32_t size2) {
    uint32_t field = 0, index = 0;
    if (hevc_disabled() || !find_tag(base, data, size, data2, size2, field, index)) return false;
    static std::mutex mutex; // the players' decode threads
    std::lock_guard lock(mutex);
    static uint32_t errors = 0;
    const uint32_t movie_id = field & 0xFFFF, type = field >> 16;
    const auto now = std::chrono::steady_clock::now();
    auto& all = players();
    if (all.find(handle) == all.end()) {
        // G211c (tanda g211b, console): the map kept every player's NVDEC decoder and frame cache for good; after 17
        // movies (gallery) the heap ran out and the next host thread could not be created. A new handle frees the
        // players idle for a second, and at most kMaxPlayers stay (the oldest goes; it would only reopen and seek).
        constexpr size_t kMaxPlayers = 2;
        for (auto it = all.begin(); it != all.end();)
            it = now - it->second.last_use > std::chrono::seconds(1) ? all.erase(it) : std::next(it);
        while (all.size() >= kMaxPlayers) {
            auto oldest = all.begin();
            for (auto it = all.begin(); it != all.end(); ++it)
                if (it->second.last_use < oldest->second.last_use) oldest = it;
            all.erase(oldest);
        }
    }
    Player& p = all[handle];
    p.last_use = now;
    if (!p.movie || p.movie->id != movie_id) {
        if (::cafe::host::nx::stats_log_enabled()) g_reads.report("so far");
        p = Player{};
        p.movie = ::cafe::title::hevc::find_movie(movie_id);
        if (!p.movie) {
            if (errors++ < 10) std::fprintf(stderr, "ttt2: video: G209: tag of movie %u, which no .hevc has\n", movie_id);
            return true; // the slice data is zeros: MPV would only make garbage
        }
        char why[160] = "";
        p.decoder = ::cafe::host::nx::video::Decoder::open(static_cast<int>(p.movie->width),
                                                            static_cast<int>(p.movie->height), true, why, sizeof why);
        const struct mallinfo mi = mallinfo();
        std::fprintf(stderr,
                     "ttt2: video: G209: movie %u (%zu H.265 frames) for criVmpv %08X: %s (G211c: %zu players, heap in use "
                     "%.1f MiB of %.1f MiB)\n",
                     movie_id, p.movie->frames.size(), handle, p.decoder ? why : "no decoder", all.size(),
                     mi.uordblks / 1048576.0, mi.arena / 1048576.0);
    }
    if (!p.decoder) return true;
    const uint32_t frame = handle + (type == 3 ? kFrameB : kFrameIP);
    const uint32_t cb = PPC_LOAD_U32(frame), cr = PPC_LOAD_U32(frame + 4), y = PPC_LOAD_U32(frame + 8);
    const uint32_t pitch_word = PPC_LOAD_U32(frame + 12), pitch = pitch_word & 0xFFFF;
    const int guest_w = static_cast<int>(PPC_LOAD_U32(handle + kWidth));
    const int guest_h = static_cast<int>(PPC_LOAD_U32(handle + kHeight));
    const int movie_w = std::min<int>(static_cast<int>(p.movie->width), guest_w);
    const int movie_h = std::min<int>(static_cast<int>(p.movie->height), guest_h);
    // G211: the chroma pitch is the high half of the pitch word (g210: 0x03000500 -> Y 1280, Cb/Cr 768; Cr - Cb = 768 x 360)
    uint32_t cpitch = pitch_word >> 16;
    if (cpitch < static_cast<uint32_t>(movie_w / 2)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "ttt2: video: G211: chroma pitch %u in %08X too small, using pitch/2\n", cpitch, pitch_word);
        }
        cpitch = pitch / 2;
    }
    if (movie_w <= 0 || movie_h <= 0 || pitch < static_cast<uint32_t>(movie_w) ||
        !::cafe::guest_memory_committed(y, pitch * movie_h) ||
        !::cafe::guest_memory_committed(cb, cpitch * (movie_h / 2)) ||
        !::cafe::guest_memory_committed(cr, cpitch * (movie_h / 2))) {
        if (errors++ < 10)
            std::fprintf(stderr, "ttt2: video: G209: criVmpv %08X frame %08X not as expected (Y %08X pitch %u)\n",
                         handle, frame, y, pitch);
        return true;
    }
    // Direct-to-guest fast path: when decoding in exact display order and not cached, skip the 1.4 MiB Cached copy.
    bool already_cached = false;
    for (const Cached& ce : p.cache) {
        if (ce.index == index) {
            already_cached = true;
            break;
        }
    }
    if (video_direct_enabled() && !already_cached && index == p.next && index < p.movie->frames.size()) {
        p.next++;
        const auto t0 = std::chrono::steady_clock::now();
        const bool read = p.reader.read(*p.movie, index, p.frame);
        g_reads.count(std::chrono::steady_clock::now() - t0);
        ::cafe::host::nx::video::Picture pic;
        if (!read || !p.decoder->decode(p.frame.data(), static_cast<int>(p.frame.size()), pic)) {
            if (errors++ < 10) std::fprintf(stderr, "ttt2: video: G209: movie %u picture %u not decoded\n", movie_id, index);
            return true;
        }
        const int w = std::min<int>(pic.width, guest_w);
        const int h = std::min<int>(pic.height, guest_h);
        if (w <= 0 || h <= 0 || pitch < static_cast<uint32_t>(w) || cpitch < static_cast<uint32_t>(w / 2) ||
            !::cafe::guest_memory_committed(y, pitch * h) ||
            !::cafe::guest_memory_committed(cb, cpitch * (h / 2)) ||
            !::cafe::guest_memory_committed(cr, cpitch * (h / 2))) {
            if (errors++ < 10)
                std::fprintf(stderr, "ttt2: video: G209: criVmpv %08X frame %08X not as expected (Y %08X pitch %u)\n",
                             handle, frame, y, pitch);
            return true;
        }
        copy_picture_to_guest(pic, base, y, cb, cr, pitch, cpitch, w, h);
    } else {
        const Cached* c = picture(p, index);
        if (!c) {
            if (errors++ < 10) std::fprintf(stderr, "ttt2: video: G209: movie %u picture %u not decoded\n", movie_id, index);
            return true;
        }
        const int w = std::min<int>(c->width, guest_w);
        const int h = std::min<int>(c->height, guest_h);
        if (w <= 0 || h <= 0 || pitch < static_cast<uint32_t>(w) || cpitch < static_cast<uint32_t>(w / 2) ||
            !::cafe::guest_memory_committed(y, pitch * h) ||
            !::cafe::guest_memory_committed(cb, cpitch * (h / 2)) ||
            !::cafe::guest_memory_committed(cr, cpitch * (h / 2))) {
            if (errors++ < 10)
                std::fprintf(stderr, "ttt2: video: G209: criVmpv %08X frame %08X not as expected (Y %08X pitch %u)\n",
                             handle, frame, y, pitch);
            return true;
        }
        for (int r = 0; r < h; ++r) std::memcpy(base + y + size_t(r) * pitch, &c->y[size_t(r) * c->width], w);
        const int cw = w / 2;
        for (int r = 0; r < h / 2; ++r) {
            std::memcpy(base + cb + size_t(r) * cpitch, &c->u[size_t(r) * (c->width / 2)], cw);
            std::memcpy(base + cr + size_t(r) * cpitch, &c->v[size_t(r) * (c->width / 2)], cw);
        }
    }
    static uint32_t shown = 0;
    if (shown++ < 3 || video_trace())
        std::fprintf(stderr, "ttt2: video: G209: movie %u picture %u (type %u) -> Y %08X Cb %08X Cr %08X pitch %u/%u%s\n",
                     movie_id, index, type, y, cb, cr, pitch, cpitch, p.decoder->hardware() ? " (NVDEC)" : " (CPU)");
    return true;
}

} // namespace

PPC_FUNC(sub_090DD6D8_orig);
PPC_FUNC(sub_090DD6D8) {
    {
        const uint32_t handle = static_cast<uint32_t>(ctx.r[3]), r4 = static_cast<uint32_t>(ctx.r[4]),
                       r5 = static_cast<uint32_t>(ctx.r[5]), r6 = static_cast<uint32_t>(ctx.r[6]);
        const uint32_t size = PPC_LOAD_U32(r4 + 4), size2 = r5 ? PPC_LOAD_U32(r5 + 4) : 0;
        if (hevc_picture(base, handle, PPC_LOAD_U32(r4), size, r5 ? PPC_LOAD_U32(r5) : 0, size2)) {
            // as MPV does: all of the picture consumed but the next start code's 00 00 01 (g209: consumed = size - 3)
            if (r6) PPC_STORE_U32(r6, size + size2 >= 3 ? size + size2 - 3 : 0);
            ctx.r[3] = 0;
            return;
        }
    }
    if (!video_trace()) {
        sub_090DD6D8_orig(ctx, base);
        return;
    }
    static uint32_t calls = 0;
    const uint32_t n = calls++;
    const bool log = n < 60 || n % 300 == 0;
    const uint32_t handle = static_cast<uint32_t>(ctx.r[3]), r4 = static_cast<uint32_t>(ctx.r[4]),
                   r5 = static_cast<uint32_t>(ctx.r[5]), r6 = static_cast<uint32_t>(ctx.r[6]),
                   r7 = static_cast<uint32_t>(ctx.r[7]);
    const uint32_t data = PPC_LOAD_U32(r4), size = PPC_LOAD_U32(r4 + 4);
    const uint32_t data2 = r5 ? PPC_LOAD_U32(r5) : 0, size2 = r5 ? PPC_LOAD_U32(r5 + 4) : 0;
    if (log) {
        uint8_t head[12] = {};
        for (uint32_t i = 0; i < 12 && i < size; ++i) head[i] = PPC_LOAD_U8(data + i);
        // the first slice start code (00 00 01 01) in the first piece
        int32_t slice = -1;
        for (uint32_t i = 0; i + 4 <= size && i < 4096; ++i)
            if (PPC_LOAD_U8(data + i) == 0 && PPC_LOAD_U8(data + i + 1) == 0 && PPC_LOAD_U8(data + i + 2) == 1 &&
                PPC_LOAD_U8(data + i + 3) == 1) {
                slice = static_cast<int32_t>(i);
                break;
            }
        const uint32_t dec = PPC_LOAD_U32(handle + 84);
        std::fprintf(stderr,
                     "ttt2: video: MPV_DecodeFrm #%u handle %08X data %08X+%u second %08X+%u r6 %08X r7 %08X "
                     "dec %08X obj420 %08X head %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X slice at %d\n",
                     n, handle, data, size, data2, size2, r6, r7, dec, PPC_LOAD_U32(handle + 420), head[0], head[1],
                     head[2], head[3], head[4], head[5], head[6], head[7], head[8], head[9], head[10], head[11],
                     slice);
        if (n == 0 || n == 3) {
            dump_words(base, "handle", handle, 0x200 / 4);
            dump_words(base, "obj420", PPC_LOAD_U32(handle + 420), 0x80 / 4);
        }
    }
    std::vector<Candidate> cand;
    const bool discover = n >= 4 && n < 12;
    if (discover) {
        collect(base, cand, handle, 0x400, 0);
        collect(base, cand, PPC_LOAD_U32(handle + 420), 0x100, 0);
        collect(base, cand, PPC_LOAD_U32(handle + 84), 0x400, 0);
    }
    sub_090DD6D8_orig(ctx, base);
    if (discover) {
        uint32_t changed = 0;
        for (const Candidate& c : cand) {
            if (sample(base, c.address) == c.sum) continue;
            if (changed++ < 40) {
                std::fprintf(stderr, "ttt2: video: #%u written at %08X (word %08X+%03X, level %u)\n", n, c.address,
                             c.where, c.offset, c.level);
                if (n == 5) // the words around it (pitch, size, the other planes)
                    dump_words(base, "around", c.where + (c.offset >= 0x20 ? c.offset - 0x20 : 0), 24);
            }
        }
        std::fprintf(stderr, "ttt2: video: #%u %zu candidates, %u written\n", n, cand.size(), changed);
    }
    if (log)
        std::fprintf(stderr, "ttt2: video: MPV_DecodeFrm #%u -> %d, consumed %u\n", n,
                     static_cast<int32_t>(ctx.r[3]), r6 ? PPC_LOAD_U32(r6) : 0);
}
