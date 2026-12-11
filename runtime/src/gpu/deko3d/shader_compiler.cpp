// G204 (nx): uam on the console for the shaders shaders.dkc does not have (shader_compiler.h).
#include "gpu/deko3d/shader_compiler.h"

#include "host/switch/threads.h"

#ifndef TTT2_NX_NO_UAM
#include <uam_api.h>
#endif

#include <switch.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>

namespace cafe::gpu::deko_compiler {
namespace {

constexpr size_t kStack = 8u << 20; // as uam-bench (G178d) and SwitchWakerHD

struct Job {
    bool vertex = false;
    bool background = false; // G207: handed over by take_done (else a compile() call waits for it)
    uint64_t key = 0;
    std::string glsl;
    std::vector<uint8_t> dksh;
    std::string log;
    double ms = 0;
    bool ok = false;
    bool done = false;
};

std::mutex g_mutex;
std::condition_variable g_cv;
std::deque<std::shared_ptr<Job>> g_queue;      // a waiting compile() goes first, the background jobs after
std::vector<std::shared_ptr<Job>> g_finished;  // background jobs done, for take_done
Thread g_thread;
bool g_running = false;
bool g_background = true;

void compiler_main(void*) {
#ifndef TTT2_NX_NO_UAM
    uam::init(true); // resident frontend (PATCHES.md, patch 5): built on the first compile and kept
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(g_mutex);
            g_cv.wait(lock, [] { return !g_queue.empty(); });
            job = std::move(g_queue.front());
            g_queue.pop_front();
        }
        const auto t0 = std::chrono::steady_clock::now();
        uam::Result r = uam::compile(job->vertex ? uam::Stage::Vertex : uam::Stage::Fragment, job->glsl.c_str());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard lock(g_mutex);
            job->ok = r.ok && !r.dksh.empty();
            job->dksh = std::move(r.dksh);
            job->log = std::move(r.log);
            job->ms = ms;
            job->done = true;
            if (job->background) g_finished.push_back(job);
        }
        g_cv.notify_all();
    }
#endif
}

} // namespace

bool start() {
    static bool tried = false;
    if (tried) return g_running;
    tried = true;
#ifdef TTT2_NX_NO_UAM
    std::fprintf(stderr, "ttt2: deko3d: G204: built without uam (TTT2_NX_UAM=OFF): missing shaders are skipped\n");
    return false;
#endif
    if (const char* v = std::getenv("TTT2_NX_SHADER_COMPILE"); v && std::strcmp(v, "0") == 0) {
        std::fprintf(stderr, "ttt2: deko3d: G204: shaders missing from shaders.dkc are not compiled here "
                             "(TTT2_NX_SHADER_COMPILE=0): their draws are skipped\n");
        return false;
    }
    const char* wait = std::getenv("TTT2_NX_SHADER_WAIT");
    g_background = !(wait && std::strcmp(wait, "1") == 0);
    // G204 (waiting): priority 0x2B, above the game's threads, so nothing on its core holds it back while a draw waits.
    // G207 (background): 0x3B, the game's own (the lowest this process may use, priority mask 0x1C-0x3B), on any core
    // it may use, preferring core 3 when the process has it (the forwarder's 4 cores), so it takes the idle time.
    const int prio = g_background ? 0x3B : 0x2B;
    Result rc = threadCreate(&g_thread, compiler_main, nullptr, nullptr, kStack, prio, -2);
    uint64_t cores = 0;
    int preferred = -1;
    if (R_SUCCEEDED(rc) && g_background) {
        cores = cafe::host::nx::process_core_mask() & 0xF;
        preferred = (cores & 0x8) ? 3 : 2;
        if (((cores >> preferred) & 1) == 0) preferred = -1;
        if (preferred >= 0) svcSetThreadCoreMask(g_thread.handle, preferred, static_cast<u32>(cores));
    }
    if (R_SUCCEEDED(rc)) rc = threadStart(&g_thread);
    g_running = R_SUCCEEDED(rc);
    std::fprintf(stderr, "ttt2: deko3d: G204: shader compiler thread (uam, %zu MiB stack): %s (0x%X); G207: %s "
                         "(prio 0x%X, preferred core %d, mask 0x%llX)\n",
                 kStack >> 20, g_running ? "ready" : "NOT made, missing shaders are skipped", rc,
                 g_background ? "in the background, draws skipped until ready" : "the draw waits (TTT2_NX_SHADER_WAIT=1)",
                 prio, preferred, static_cast<unsigned long long>(cores));
    return g_running;
}

bool running() {
    return g_running;
}

bool background() {
    return g_running && g_background;
}

bool compile(bool vertex, const std::string& glsl, std::vector<uint8_t>& dksh, std::string& log, double& ms) {
    if (!g_running) {
        log = "the compiler thread is not running";
        return false;
    }
    auto job = std::make_shared<Job>();
    job->vertex = vertex;
    job->glsl = glsl;
    {
        std::lock_guard lock(g_mutex);
        g_queue.push_front(job);
    }
    g_cv.notify_all();
    {
        std::unique_lock lock(g_mutex);
        g_cv.wait(lock, [&] { return job->done; });
    }
    dksh = std::move(job->dksh);
    log = std::move(job->log);
    ms = job->ms;
    return job->ok;
}

bool submit(uint64_t key, bool vertex, std::string glsl) {
    if (!g_running) return false;
    auto job = std::make_shared<Job>();
    job->vertex = vertex;
    job->background = true;
    job->key = key;
    job->glsl = std::move(glsl);
    {
        std::lock_guard lock(g_mutex);
        g_queue.push_back(std::move(job));
    }
    g_cv.notify_all();
    return true;
}

void take_done(std::vector<Done>& out) {
    std::vector<std::shared_ptr<Job>> jobs;
    {
        std::lock_guard lock(g_mutex);
        if (g_finished.empty()) return;
        jobs.swap(g_finished);
    }
    for (auto& j : jobs) {
        Done d;
        d.key = j->key;
        d.vertex = j->vertex;
        d.ok = j->ok;
        d.dksh = std::move(j->dksh);
        d.log = std::move(j->log);
        d.glsl_bytes = j->glsl.size();
        d.ms = j->ms;
        out.push_back(std::move(d));
    }
}

} // namespace cafe::gpu::deko_compiler
