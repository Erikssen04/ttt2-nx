#pragma once

// G209: H.265 pictures of the title's movies on the Switch's NVDEC (devkitPro's FFmpeg 7.1 with the nvtegra
// backend), or FFmpeg's software decoder when NVDEC does not open (Ryujinx emulates no HEVC NVDEC). Our own code
// on FFmpeg's public API (nothing taken from other ports).

#include <cstdint>
#include <memory>

namespace cafe::host::nx::video {

// A decoded picture, YUV 4:2:0: y (pitch y_pitch) and either uv interleaved (nv12, pitch uv_pitch) or u and v
// (pitch uv_pitch each). Valid until the next call on the decoder.
struct Picture {
    const uint8_t* y = nullptr;
    const uint8_t* u = nullptr;
    const uint8_t* v = nullptr;
    int y_pitch = 0, uv_pitch = 0, width = 0, height = 0;
    bool nv12 = false;
};

class Decoder {
  public:
    // hw: try NVDEC first. Null if neither path opens. `why` (may be null) gets a line of what opened.
    static std::unique_ptr<Decoder> open(int width, int height, bool hw, char* why, int why_size);
    virtual ~Decoder() = default;
    // One frame's bytes (Annex B, one access unit, no reordering). True and `out` filled when a picture came out.
    virtual bool decode(const uint8_t* data, int size, Picture& out) = 0;
    virtual void flush() = 0;
    virtual bool hardware() const = 0;
};

} // namespace cafe::host::nx::video
