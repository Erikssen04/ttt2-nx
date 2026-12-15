// nx F3.1: host/audio.h on the Switch over audout (48 kHz stereo S16), as host/audio.cpp over SDL3 on the PC.
// AX (os/ax.cpp) hands 144 frames every 3 ms; they gather in a slot of kSlotFrames, which goes to audout when
// full. queued_audio_frames() counts what audout still holds plus the slot being filled, so AX's clock follows
// the device's as on the PC (kAudioQueueTarget = 2048 frames, ~43 ms). Never blocks: AX's thread runs the title's
// interrupt callbacks. A device that runs dry gets a slot of silence; a backlog over 250 ms is dropped.
// TTT2_AUDIO=0: no device (AX on its own clock, as in F1). TTT2_AUDIO_VOLUME=<percent>.

#include "host/audio.h"

#include <switch.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace cafe::host {
namespace {

constexpr uint32_t kSlots = 12;
constexpr uint32_t kSlotFrames = 1024;                   // 21.3 ms (4 KiB = exact 0x1000 page; clean in G2/G4 cinematics)
constexpr uint32_t kSlotDataBytes = kSlotFrames * 2 * 2; // 4096 B stereo S16
constexpr uint32_t kSlotBufferBytes = 0x1000;            // 4 KiB: audout wants 0x1000-aligned buffers and buffer_size

struct Slot {
    AudioOutBuffer buffer{};
    bool busy = false;
};

std::mutex g_mutex;
bool g_active = false;
float g_volume = 1.0f;
int16_t* g_pool = nullptr;
Slot g_slots[kSlots];
uint32_t g_busy = 0;      // slots held by audout
int g_filling = -1;       // the slot being filled (-1: none)
uint32_t g_filled = 0;    // frames in it
uint64_t g_underruns = 0, g_dropped = 0, g_no_slot = 0;
bool g_audio_stats = false; // G185b: TTT2_NX_AUDIO_STATS=1 logs 10 s queue latency stats
uint64_t g_stat_q_sum = 0;
uint32_t g_stat_q_min = UINT32_MAX, g_stat_q_max = 0;
uint32_t g_stat_busy_min = UINT32_MAX, g_stat_busy_max = 0;
uint32_t g_stat_samples = 0;
int64_t g_stat_last_us = 0, g_stat_max_gap_us = 0;

// Startup announcer "Good morning" (se_Aly_SeStart tone 3: morning_c, IDSP DSP-ADPCM in data028.bin).
// Decoded directly from the user's game files on open_audio() because the Wii U title does not mount
// the arcade-only se_Aly_SeStart bank automatically. Mixed into audout as the initial loading icon appears.
std::vector<float> g_good_morning_pcm;
size_t g_good_morning_pos = 0;
uint32_t g_good_morning_wait_frames = 156000; // ~3.25 s after first AX audio frame (matches bottom-right loading icon)
bool g_good_morning_logged = false;

uint32_t read_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
int16_t read_be16(const uint8_t* p) {
    return static_cast<int16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

void load_startup_good_morning() {
    const char* v = std::getenv("TTT2_NX_STARTUP_GOOD_MORNING");
    if (v && std::strcmp(v, "0") == 0) return;

    // se_Aly_SeStart PACK + 0xA5C0 in EU v16 data028.bin (verified IDSP header: 44100 Hz mono, 0x6D00 B ADPCM).
    constexpr long kMorningIdspOffset = 0x85846D0L + 0xA5C0L;
    std::FILE* f = std::fopen("sdmc:/switch/ttt2-nx/game/content/hdd/data028.bin", "rb");
    if (!f) return;
    uint8_t hdr[0xA0];
    const bool ok_hdr = (std::fseek(f, kMorningIdspOffset, SEEK_SET) == 0 && std::fread(hdr, 1, sizeof(hdr), f) == sizeof(hdr));
    if (!ok_hdr || std::memcmp(hdr, "IDSP", 4) != 0) {
        std::fclose(f);
        std::fprintf(stderr, "ttt2: audio: startup good morning: IDSP header not found in data028.bin\n");
        return;
    }
    const uint32_t sr = read_be32(hdr + 0x0C);
    const uint32_t nsamp = read_be32(hdr + 0x10);
    const uint32_t data_off = read_be32(hdr + 0x28);
    const uint32_t data_sz = read_be32(hdr + 0x2C);
    if (sr < 8000 || sr > 96000 || nsamp == 0 || nsamp > 480000 || data_off < 0xA0 || data_sz == 0 || data_sz > 512 * 1024) {
        std::fclose(f);
        return;
    }
    int16_t coefs[16];
    for (int i = 0; i < 16; ++i) coefs[i] = read_be16(hdr + 0x5C + i * 2);

    std::vector<uint8_t> adpcm(data_sz);
    const bool ok_data = (std::fseek(f, kMorningIdspOffset + static_cast<long>(data_off), SEEK_SET) == 0 &&
                          std::fread(adpcm.data(), 1, data_sz, f) == data_sz);
    std::fclose(f);
    if (!ok_data) return;

    std::vector<float> src;
    src.reserve(nsamp);
    int32_t h1 = 0, h2 = 0;
    size_t off = 0;
    while (src.size() < nsamp && off < adpcm.size()) {
        const uint8_t fh = adpcm[off++];
        const int32_t scale = 1 << (fh & 0xF);
        const int32_t cidx = (fh >> 4) & 0x7;
        const int32_t c1 = coefs[cidx * 2];
        const int32_t c2 = coefs[cidx * 2 + 1];
        for (int b = 0; b < 7 && off < adpcm.size() && src.size() < nsamp; ++b) {
            const uint8_t byte = adpcm[off++];
            for (int shift = 4; shift >= 0 && src.size() < nsamp; shift -= 4) {
                int32_t nib = (byte >> shift) & 0xF;
                if (nib >= 8) nib -= 16;
                int32_t s = ((nib * scale) << 11) + 1024 + c1 * h1 + c2 * h2;
                s >>= 11;
                if (s > 32767) s = 32767;
                else if (s < -32768) s = -32768;
                h2 = h1;
                h1 = s;
                src.push_back(static_cast<float>(s) / 32768.0f);
            }
        }
    }
    if (src.empty()) return;

    // Linear resample src (sr Hz) -> kAudioRate (48000 Hz) mono float.
    const size_t out_len = static_cast<size_t>((static_cast<uint64_t>(src.size()) * kAudioRate) / sr);
    g_good_morning_pcm.resize(out_len);
    const double step = static_cast<double>(sr) / static_cast<double>(kAudioRate);
    for (size_t i = 0; i < out_len; ++i) {
        const double pos = i * step;
        const size_t i0 = static_cast<size_t>(pos);
        const size_t i1 = std::min(i0 + 1, src.size() - 1);
        const float frac = static_cast<float>(pos - static_cast<double>(i0));
        g_good_morning_pcm[i] = (src[i0] * (1.0f - frac) + src[i1] * frac) * 0.80f;
    }
    g_good_morning_pos = 0;
    g_good_morning_logged = false;
    std::fprintf(stderr, "ttt2: audio: startup good morning loaded (%u Hz -> %u Hz, %zu frames)\n",
                 sr, kAudioRate, g_good_morning_pcm.size());
}

int16_t to_s16(float f) {
    if (!(f > -1.0f)) return f != f ? 0 : -32768; // NaN: 0
    if (f >= 1.0f) return 32767;
    return static_cast<int16_t>(f * 32767.0f);
}

void reclaim() {
    for (uint32_t i = 0; i < kSlots; ++i) {
        AudioOutBuffer* released = nullptr;
        u32 count = 0;
        if (R_FAILED(audoutGetReleasedAudioOutBuffer(&released, &count)) || count == 0 || released == nullptr) break;
        for (Slot& s : g_slots) {
            if (&s.buffer == released && s.busy) {
                s.busy = false;
                --g_busy;
            }
        }
    }
}

int free_slot() {
    for (uint32_t i = 0; i < kSlots; ++i) {
        if (!g_slots[i].busy && static_cast<int>(i) != g_filling) return static_cast<int>(i);
    }
    return -1;
}

bool submit(int slot) {
    Slot& s = g_slots[slot];
    s.buffer.data_size = kSlotDataBytes;
    s.buffer.data_offset = 0;
    armDCacheFlush(s.buffer.buffer, kSlotDataBytes);
    if (R_FAILED(audoutAppendAudioOutBuffer(&s.buffer))) return false;
    s.busy = true;
    ++g_busy;
    return true;
}

} // namespace

void open_audio() {
    if (const char* volume = std::getenv("TTT2_AUDIO_VOLUME")) {
        g_volume = std::clamp(static_cast<float>(std::atof(volume)) / 100.0f, 0.0f, 1.0f);
    }
    if (const char* setting = std::getenv("TTT2_AUDIO"); setting && std::strcmp(setting, "0") == 0) {
        std::fprintf(stderr, "ttt2: audio: off (TTT2_AUDIO=0)\n");
        return;
    }
    Result rc = audoutInitialize();
    if (R_FAILED(rc)) {
        std::fprintf(stderr, "ttt2: audio: audoutInitialize failed (0x%X); no sound\n", rc);
        return;
    }
    if (audoutGetSampleRate() != kAudioRate || audoutGetChannelCount() != 2 ||
        audoutGetPcmFormat() != PcmFormat_Int16) {
        std::fprintf(stderr, "ttt2: audio: audout is %u Hz, %u channels, format %d; no sound\n", audoutGetSampleRate(),
                     audoutGetChannelCount(), static_cast<int>(audoutGetPcmFormat()));
        audoutExit();
        return;
    }
    g_pool = static_cast<int16_t*>(std::aligned_alloc(0x1000, kSlots * kSlotBufferBytes));
    if (g_pool == nullptr) {
        std::fprintf(stderr, "ttt2: audio: no memory for the buffers; no sound\n");
        audoutExit();
        return;
    }
    std::memset(g_pool, 0, kSlots * kSlotBufferBytes);
    for (uint32_t i = 0; i < kSlots; ++i) {
        g_slots[i].buffer.buffer = reinterpret_cast<uint8_t*>(g_pool) + i * kSlotBufferBytes;
        g_slots[i].buffer.buffer_size = kSlotBufferBytes;
    }
    rc = audoutStartAudioOut();
    if (R_FAILED(rc)) {
        std::fprintf(stderr, "ttt2: audio: audoutStartAudioOut failed (0x%X); no sound\n", rc);
        audoutExit();
        return;
    }
    // Start with the target queued in silence, as the PC's first refill.
    for (uint32_t i = 0; i < kAudioQueueTarget / kSlotFrames; ++i) submit(static_cast<int>(i));
    if (const char* st = std::getenv("TTT2_NX_AUDIO_STATS"); st && (std::strcmp(st, "1") == 0 || std::strcmp(st, "on") == 0)) {
        g_audio_stats = true;
    }
    g_active = true;
    std::fprintf(stderr, "ttt2: audio: audout %u Hz stereo, %u slots of %u frames, volume %.0f%% (stats=%s)\n", kAudioRate, kSlots,
                 kSlotFrames, g_volume * 100.0f, g_audio_stats ? "on" : "off");
    load_startup_good_morning();
}

bool audio_device_active() { return g_active; }

void queue_audio(const float* frames, uint32_t count) {
    if (!g_active) return;
    std::lock_guard lock(g_mutex);
    reclaim();
    const uint32_t queued = g_busy * kSlotFrames + g_filled;
    if (g_audio_stats) {
        const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
        if (g_stat_last_us != 0) {
            const int64_t gap = now_us - g_stat_last_us;
            if (gap > g_stat_max_gap_us) g_stat_max_gap_us = gap;
        }
        g_stat_last_us = now_us;
        g_stat_q_sum += queued;
        if (queued < g_stat_q_min) g_stat_q_min = queued;
        if (queued > g_stat_q_max) g_stat_q_max = queued;
        if (g_busy < g_stat_busy_min) g_stat_busy_min = g_busy;
        if (g_busy > g_stat_busy_max) g_stat_busy_max = g_busy;
        ++g_stat_samples;
    }
    if (queued > kAudioRate / 4) { // a stalled device: drop rather than let it grow
        g_dropped += count;
        return;
    }
    if (g_busy == 0) { // about to run dry (start, a stall): a slot of silence first
        if (const int s = free_slot(); s >= 0) {
            std::memset(g_slots[s].buffer.buffer, 0, kSlotDataBytes);
            submit(s);
            ++g_underruns;
        }
    }
    for (uint32_t done = 0; done < count;) {
        if (g_filling < 0) {
            g_filling = free_slot();
            g_filled = 0;
            if (g_filling < 0) { // all held by audout (cannot happen under the 250 ms check, kept safe)
                ++g_no_slot;
                return;
            }
        }
        int16_t* out = static_cast<int16_t*>(g_slots[g_filling].buffer.buffer) + 2 * g_filled;
        const uint32_t n = std::min(count - done, kSlotFrames - g_filled);
        if (!g_good_morning_pcm.empty()) {
            for (uint32_t f = 0; f < n; ++f) {
                float add = 0.0f;
                if (g_good_morning_wait_frames > 0) {
                    --g_good_morning_wait_frames;
                } else if (g_good_morning_pos < g_good_morning_pcm.size()) {
                    if (!g_good_morning_logged) {
                        g_good_morning_logged = true;
                        std::fprintf(stderr, "ttt2: audio: startup good morning playing (%zu frames)\n",
                                     g_good_morning_pcm.size());
                    }
                    add = g_good_morning_pcm[g_good_morning_pos++];
                }
                const float l = std::clamp(frames[2 * (done + f)] + add, -1.0f, 1.0f);
                const float r = std::clamp(frames[2 * (done + f) + 1] + add, -1.0f, 1.0f);
                out[2 * f] = to_s16(l * g_volume);
                out[2 * f + 1] = to_s16(r * g_volume);
            }
            if (g_good_morning_pos >= g_good_morning_pcm.size()) {
                g_good_morning_pcm.clear();
                g_good_morning_pcm.shrink_to_fit();
            }
        } else {
            for (uint32_t i = 0; i < 2 * n; ++i) out[i] = to_s16(frames[2 * done + i] * g_volume);
        }
        g_filled += n;
        done += n;
        if (g_filled == kSlotFrames) {
            submit(g_filling);
            g_filling = -1;
            g_filled = 0;
        }
    }
    // A line every ~10 s (3333 AX frames): full latency stats when TTT2_NX_AUDIO_STATS=1, else only on errors.
    static uint32_t calls = 0;
    if (++calls % 3333 == 0) {
        if (g_audio_stats && g_stat_samples > 0) {
            const double avg_fr = static_cast<double>(g_stat_q_sum) / static_cast<double>(g_stat_samples);
            const double kMsPerFr = 1000.0 / static_cast<double>(kAudioRate);
            std::fprintf(
                stderr,
                "ttt2: audio: stats (10s): queued avg %.1f ms (min %.1f, max %.1f; %u..%u fr) | busy %u..%u/%u | "
                "ax_gap max %.1f ms | underruns %llu, dropped %llu, no_slot %llu\n",
                avg_fr * kMsPerFr, g_stat_q_min * kMsPerFr, g_stat_q_max * kMsPerFr, g_stat_q_min, g_stat_q_max,
                g_stat_busy_min, g_stat_busy_max, kSlots, static_cast<double>(g_stat_max_gap_us) / 1000.0,
                static_cast<unsigned long long>(g_underruns), static_cast<unsigned long long>(g_dropped),
                static_cast<unsigned long long>(g_no_slot));
            g_stat_q_sum = 0;
            g_stat_q_min = UINT32_MAX;
            g_stat_q_max = 0;
            g_stat_busy_min = UINT32_MAX;
            g_stat_busy_max = 0;
            g_stat_samples = 0;
            g_stat_max_gap_us = 0;
            g_underruns = g_dropped = g_no_slot = 0;
        } else if (g_underruns || g_dropped || g_no_slot) {
            std::fprintf(stderr, "ttt2: audio: %llu underruns, %llu frames dropped (backlog), %llu without a slot; %u queued\n",
                         static_cast<unsigned long long>(g_underruns), static_cast<unsigned long long>(g_dropped),
                         static_cast<unsigned long long>(g_no_slot), queued);
            g_underruns = g_dropped = g_no_slot = 0;
        }
    }
}

uint32_t queued_audio_frames() {
    if (!g_active) return 0;
    std::lock_guard lock(g_mutex);
    reclaim();
    return g_busy * kSlotFrames + g_filled;
}

} // namespace cafe::host
