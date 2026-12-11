#pragma once

// nx G218: the periodic statistics in the log (the HUD line every 2 s, the heartbeat's and the renderer's 10 s
// reports, the video's "so far" lines) only with [dev] TTT2_NX_STATS=1. The release default is off
// (main_switch.cpp, kReleaseDefaults); one-off lines (start-up, errors, a video opened or closed) are always written.

#include <cstdlib>
#include <cstring>

namespace cafe::host::nx {

inline bool stats_log_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_STATS");
        return v != nullptr && std::strcmp(v, "0") != 0;
    }();
    return on;
}

} // namespace cafe::host::nx
