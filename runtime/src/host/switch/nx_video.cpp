// G209: nx_video.h on FFmpeg (libavcodec HEVC, hwdevice NVTEGRA).

#include "host/switch/nx_video.h"
#include "host/switch/stats_log.h" // G218

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__SWITCH__) && defined(TTT2_NX_VIDEO)
#include <switch.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/nvtegra.h>
#include <libavutil/pixdesc.h>
}

namespace cafe::host::nx::video {

namespace {

// G211d (tanda g211c, console: a CPU exception in malloc, the heap's free list overwritten, right after the first
// movie's decoder was closed while the second one was still open). devkitPro's FFmpeg 7.1 av_nvtegra_driver_init
// (read in libavutil.a's nvtegra.o) hands its first caller the static g_driver_state_ref itself, not a new reference;
// later callers get av_buffer_ref of it, and the static is cleared only when the state's last reference goes. Each
// NVDEC device takes one. So closing the first device while another holds the state frees the AVBufferRef the static
// still points to, and the next device's av_buffer_ref adds one to a word of whatever block was given that memory:
// heap corruption (G211c frees idle players, so it happened as soon as the second movie opened after the first).
// Fix: take the first reference once for the process and never drop it, so the static stays
// valid and every device gets a reference of its own. The driver stays open between movies.
// G212d (tanda g212c: 10297 of 14436 log lines were nvtegra's "Frame address/pitch not aligned to 256, falling back
// to cpu transfer", one per picture, written from the decode thread): that warning is logged once; every other FFmpeg
// message goes on to FFmpeg's own callback.
void filter_ffmpeg_log(void* avcl, int level, const char* fmt, va_list vl) {
    if (fmt && std::strstr(fmt, "not aligned to 256")) {
        static std::once_flag shown;
        std::call_once(shown, [] {
            std::fprintf(stderr, "ttt2: video: G212d: nvtegra copies each picture by CPU (its \"not aligned to 256\" "
                                 "warning is logged only this once)\n");
        });
        return;
    }
    av_log_default_callback(avcl, level, fmt, vl);
}

void keep_nvtegra_driver() {
    static std::once_flag once;
    std::call_once(once, [] {
        av_log_set_callback(filter_ffmpeg_log);
        AVBufferRef* kept = av_nvtegra_driver_init();
        std::fprintf(stderr, "ttt2: video: G211d: nvtegra driver state kept for the process (%s)\n",
                     kept ? "ok" : "failed");
    });
}

// G212b: TTT2_NX_VIDEO_VIC=1 has the VIC copy the picture. G212c (tanda g212: the intro froze after its first
// pictures; nvtegra waits for each VIC job with no time limit): off by default, FFmpeg's CPU copy.
bool vic_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_VIDEO_VIC");
        const bool r = v && std::strcmp(v, "1") == 0;
        std::fprintf(stderr, "ttt2: video: G212b: NVDEC pictures copied by the VIC into an aligned picture "
                             "(TTT2_NX_VIDEO_VIC): %s\n", r ? "on" : "off");
        return r;
    }();
    return on;
}

void no_free(void*, uint8_t*) {}

AVPixelFormat pick_nvtegra(AVCodecContext*, const AVPixelFormat* formats) {
    for (const AVPixelFormat* f = formats; *f != AV_PIX_FMT_NONE; ++f)
        if (*f == AV_PIX_FMT_NVTEGRA) return *f;
    return formats[0];
}

class FfDecoder final : public Decoder {
  public:
    ~FfDecoder() override {
        report_transfer("closed");
        av_frame_free(&frame_);
        av_frame_free(&sw_);
        av_frame_free(&vic_); // its buffer reference frees nothing: vic_buf_ goes after it
        std::free(vic_buf_);
        av_packet_free(&packet_);
        avcodec_free_context(&ctx_);
        av_buffer_unref(&device_);
    }

    bool open(int width, int height, bool hw, char* why, int why_size) {
        const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_HEVC);
        if (!codec) return false;
        ctx_ = avcodec_alloc_context3(codec);
        frame_ = av_frame_alloc();
        sw_ = av_frame_alloc();
        vic_ = av_frame_alloc();
        packet_ = av_packet_alloc();
        if (!ctx_ || !frame_ || !sw_ || !vic_ || !packet_) return false;
        ctx_->width = width;
        ctx_->height = height;
        int hw_err = 0;
        if (hw) {
            keep_nvtegra_driver();
            hw_err = av_hwdevice_ctx_create(&device_, AV_HWDEVICE_TYPE_NVTEGRA, nullptr, nullptr, 0);
            if (hw_err >= 0) {
                ctx_->hw_device_ctx = av_buffer_ref(device_);
                ctx_->get_format = pick_nvtegra;
            }
        }
        if (!device_) ctx_->thread_count = 2; // software: two of the title's cores are free during movies
        const int err = avcodec_open2(ctx_, codec, nullptr);
        if (err < 0) return false;
        hardware_ = device_ != nullptr;
        if (why)
            std::snprintf(why, why_size, "HEVC %dx%d on %s (%s)", width, height, hardware_ ? "NVDEC" : "the CPU",
                          hardware_ ? "nvtegra" : (hw ? "NVDEC did not open" : "software asked for"));
        (void)hw_err;
        return true;
    }

    bool decode(const uint8_t* data, int size, Picture& out) override {
        packet_->data = const_cast<uint8_t*>(data);
        packet_->size = size;
        if (avcodec_send_packet(ctx_, packet_) < 0) return false;
        if (avcodec_receive_frame(ctx_, frame_) < 0) return false;
        const AVFrame* f = frame_;
        if (frame_->format == AV_PIX_FMT_NVTEGRA) {
            const uint64_t t0 = armGetSystemTick();
            bool vic = false;
            if (vic_wanted() && !vic_failed_ && vic_picture(frame_->width, frame_->height)) {
                if (av_hwframe_transfer_data(vic_, frame_, 0) >= 0) {
                    // nvtegra cleans and invalidates the lines before the VIC writes; again after, so no line the
                    // CPU fetched meanwhile is read
                    armDCacheFlush(vic_buf_, vic_size_);
                    vic = true;
                } else {
                    vic_failed_ = true;
                    std::fprintf(stderr, "ttt2: video: G212b: the VIC copy failed: FFmpeg's CPU copy from here on\n");
                }
            }
            if (vic) {
                f = vic_;
            } else {
                av_frame_unref(sw_);
                if (av_hwframe_transfer_data(sw_, frame_, 0) < 0) return false;
                f = sw_;
            }
            count_transfer(armGetSystemTick() - t0, vic);
        }
        out.width = f->width;
        out.height = f->height;
        out.y = f->data[0];
        out.y_pitch = f->linesize[0];
        if (f->format == AV_PIX_FMT_NV12) {
            out.nv12 = true;
            out.u = f->data[1];
            out.v = nullptr;
            out.uv_pitch = f->linesize[1];
        } else { // AV_PIX_FMT_YUV420P (software)
            out.nv12 = false;
            out.u = f->data[1];
            out.v = f->data[2];
            out.uv_pitch = f->linesize[1];
        }
        return true;
    }

    void flush() override { avcodec_flush_buffers(ctx_); }
    bool hardware() const override { return hardware_; }

  private:
    // G212b (tanda g211d: every picture logged "Frame address/pitch not aligned to 256, falling back to cpu
    // transfer"). devkitPro's nvtegra_transfer_data (read in libavutil.a's hwcontext_nvtegra.o) copies with the VIC
    // only when every plane's address and pitch of the destination are 256-aligned, mapping the destination's
    // buffers for the VIC (from their pages) each time; FFmpeg's own picture is not aligned, so the CPU un-tiled the
    // surface. vic_ is the decoder's own NV12 picture (the surface's format, which the CPU path gave too): planes and
    // pitches 256-aligned, in whole pages of its own so the cache operations touch nothing else.
    bool vic_picture(int w, int h) {
        if (vic_buf_ && vic_w_ == w && vic_h_ == h) return true;
        av_frame_unref(vic_);
        std::free(vic_buf_);
        vic_buf_ = nullptr;
        const auto align = [](size_t x, size_t a) { return (x + a - 1) & ~(a - 1); };
        const size_t pitch = align(size_t(w), 256);
        const size_t y_size = align(pitch * size_t(h), 256);
        const size_t uv_size = align(pitch * size_t((h + 1) / 2), 256);
        vic_size_ = align(y_size + uv_size, 0x1000);
        vic_buf_ = static_cast<uint8_t*>(std::aligned_alloc(0x1000, vic_size_));
        if (!vic_buf_) {
            vic_failed_ = true;
            return false;
        }
        std::memset(vic_buf_, 0, vic_size_);
        armDCacheFlush(vic_buf_, vic_size_);
        vic_->buf[0] = av_buffer_create(vic_buf_, vic_size_, no_free, nullptr, 0);
        if (!vic_->buf[0]) {
            vic_failed_ = true;
            return false;
        }
        vic_->format = AV_PIX_FMT_NV12;
        vic_->width = w;
        vic_->height = h;
        vic_->data[0] = vic_buf_;
        vic_->data[1] = vic_buf_ + y_size;
        vic_->linesize[0] = vic_->linesize[1] = static_cast<int>(pitch);
        vic_->extended_data = vic_->data;
        vic_w_ = w;
        vic_h_ = h;
        std::fprintf(stderr, "ttt2: video: G212b: aligned NV12 picture %dx%d for the VIC, %zu B\n", w, h, vic_size_);
        return true;
    }

    // G212a: the time av_hwframe_transfer_data takes to bring each NVDEC picture to memory the CPU reads (nvtegra's
    // VIC copy, or its CPU fallback that un-tiles the surface), logged every 600 pictures and when the decoder closes.
    void count_transfer(uint64_t ticks, bool vic) {
        ++(vic ? xfer_vic_ : xfer_cpu_);
        xfer_ticks_ += ticks;
        if (ticks > xfer_max_) xfer_max_ = ticks;
        if ((xfer_vic_ + xfer_cpu_) % 600 == 0 && stats_log_enabled()) report_transfer("so far"); // G218
    }
    void report_transfer(const char* when) const {
        const uint64_t n = xfer_vic_ + xfer_cpu_;
        if (!n) return;
        std::fprintf(stderr,
                     "ttt2: video: G212a: picture transfer %s: %llu pictures (VIC %llu, CPU %llu), %.2f ms each, "
                     "max %.2f ms\n",
                     when, static_cast<unsigned long long>(n), static_cast<unsigned long long>(xfer_vic_),
                     static_cast<unsigned long long>(xfer_cpu_), armTicksToNs(xfer_ticks_) / 1e6 / double(n),
                     armTicksToNs(xfer_max_) / 1e6);
    }

    AVCodecContext* ctx_ = nullptr;
    AVBufferRef* device_ = nullptr;
    AVFrame* frame_ = nullptr;
    AVFrame* sw_ = nullptr;
    AVFrame* vic_ = nullptr; // G212b
    uint8_t* vic_buf_ = nullptr;
    size_t vic_size_ = 0;
    int vic_w_ = 0, vic_h_ = 0;
    bool vic_failed_ = false;
    AVPacket* packet_ = nullptr;
    bool hardware_ = false;
    uint64_t xfer_vic_ = 0, xfer_cpu_ = 0, xfer_ticks_ = 0, xfer_max_ = 0; // G212a
};

} // namespace

std::unique_ptr<Decoder> Decoder::open(int width, int height, bool hw, char* why, int why_size) {
    auto d = std::make_unique<FfDecoder>();
    if (d->open(width, height, hw, why, why_size)) return d;
    if (hw) { // NVDEC opened but the decoder did not: software
        d = std::make_unique<FfDecoder>();
        if (d->open(width, height, false, why, why_size)) return d;
    }
    return nullptr;
}

} // namespace cafe::host::nx::video

#else

namespace cafe::host::nx::video {
std::unique_ptr<Decoder> Decoder::open(int, int, bool, char* why, int why_size) {
    if (why) std::snprintf(why, why_size, "no H.265 decoder in this build (TTT2_NX_VIDEO off)");
    return nullptr;
}
} // namespace cafe::host::nx::video

#endif
