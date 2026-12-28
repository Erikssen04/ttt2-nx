// nx: the Switch program's entry point, in place of runtime/src/main.cpp (which
// also installs the port on a PC and opens an SDL window). Phase F1: the null
// GPU backend, no sound, input from TTT2_INPUT_SCRIPT.
//
// SD card layout (sdmc:/switch/ttt2-nx/):
//   ttt2-nx.nro
//   game/{code,content,meta}/   the extracted EU v16 game
//   save/                       the title's saves
//   settings.ini                [game]: the player's settings; [dev]: NAME=VALUE lines become
//   environment variables at start
//                               (TTT2_INPUT_SCRIPT, TTT2_TRACE_*, ...)
//   logs/console logs/ttt2-nx.log   appended, one "NEW SESSION" marker per
//   start

#include "cafe/export.h"
#include "cafe/generated.h"
#include "cafe/guest.h"
#include "cafe/runtime.h"
#include "cafe/sysmem.h"
#include "cafe/vfs.h"

#include "host/audio.h"
#include "host/switch/crash.h"
#include "host/switch/debug_menu.h"
#include "host/switch/frametrace.h"
#include "host/switch/guest_memory.h"
#include "host/switch/input.h"
#include "host/switch/stats_log.h" // G218
#include "host/switch/threads.h"
#include "title/controllers.h"
#include "title/presentation.h"
#include "title/roster.h"
#include "title/solo_ghost.h"

#include <switch.h>

#include <atomic>
#include <cctype> // G204
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <iterator> // G228: std::size
#include <string>
#include <sys/stat.h>
#include <thread>
#include <utility>
#include <vector>
#include <unistd.h>

namespace cafe::os {
void init_heaps(uint32_t mem2_begin);
int run_main_thread(uint32_t entry, uint32_t argc, uint32_t argv,
                    uint32_t stack_size, uint32_t sda_base, uint32_t sda2_base);
void set_system_language(uint32_t language);
void set_player_name(const char *name);
} // namespace cafe::os

namespace {

constexpr const char *kRoot = "sdmc:/switch/ttt2-nx";

void make_dirs(const std::string &path) {
  for (size_t at = std::strlen("sdmc:/");
       (at = path.find('/', at + 1)) != std::string::npos;) {
    mkdir(path.substr(0, at).c_str(), 0777);
  }
  mkdir(path.c_str(), 0777);
}

void open_log() {
  const std::string dir = std::string(kRoot) + "/logs/console logs";
  make_dirs(dir);
  if (!std::freopen((dir + "/ttt2-nx.log").c_str(), "a", stderr))
    return;
  std::setvbuf(stderr, nullptr, _IOFBF,
               65536); // G185a: 64 KiB buffer so 10 s stats dumps never stall GPU thread
  const std::time_t now = std::time(nullptr);
  char when[32];
  std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S", std::localtime(&now));
  std::fprintf(stderr,
               "\n==================== NEW SESSION %s ====================\n",
               when);
  std::fflush(stderr);
}

void start_log_flusher() {
  // G185a: flush buffered log every 5 s without fsync() every 2 s (periodic
  // fsync() stalls Switch SD/FAT32 reads and _flockfile(stderr) for 50-500 ms).
  // Set TTT2_NX_LOG_FSYNC=1 to restore 2 s fsync if debugging hard hangs.
  const char *fsync_env = std::getenv("TTT2_NX_LOG_FSYNC");
  const bool do_fsync = fsync_env && std::strcmp(fsync_env, "1") == 0;
  std::thread([do_fsync] {
    for (;;) {
      svcSleepThread(do_fsync ? 2'000'000'000ULL : 5'000'000'000ULL);
      std::fflush(stderr);
      if (do_fsync)
        fsync(fileno(stderr));
    }
  }).detach();
}

// Logged once the log is open. A function-local static: a global would be
// constructed after the priority-101 constructor below has written to it.
std::string &dev_report() {
  static std::string report;
  return report;
}

// settings.ini. G204: two sections.
//   [game]  what the player sets (kGameKeys: readable names and values, on/off); the file is written with these
//           defaults when it is missing.
//   [dev]   NAME=VALUE lines become environment variables as they are (development switches, not in the default
//           file; a [dev] line wins over [game]).
// G228: [docked] and [handheld] take the graphics keys (kGameKeys' first kProfileKeys) of each mode's profile, as
// TTT2_NX_DOCKED_* / TTT2_NX_HANDHELD_* (the name without TTT2_NX_); a key a profile leaves out takes [game]'s.
// With AutoProfile=on (TTT2_NX_AUTO_PROFILE) debug_menu.cpp switches profile when the console docks or undocks.
// What the port needs to run as tested (deko3d, the console's vsync) is a built-in default (kReleaseDefaults), so the
// file only holds the player's choices.
// A priority-101 constructor, before the static initialisers: vfs.cpp,
// os/fs.cpp and os/ax.cpp read their TTT2_TRACE_* variables there (libnx has
// mounted the SD card by then, as SwitchWakerHD relies on too).
namespace {

constexpr const char *kSettingsPath = "sdmc:/switch/ttt2-nx/settings.ini";

struct GameKey {
  const char *key, *env;
  bool on_off; // on/off (also yes/no, true/false, 1/0) -> 1/0
  bool keep_case = false;
};
constexpr GameKey kGameKeys[] = {
    {"Resolution", "TTT2_NX_RES", false},     {"Shadows", "TTT2_NX_SHADOWS", false},
    {"FXAA", "TTT2_NX_FXAA", true},           {"GSR1", "TTT2_NX_GSR1", true},
    {"Bloom", "TTT2_NX_BLOOM", true},
    {"DepthOfField", "TTT2_NX_DOF", true},    {"LightShafts", "TTT2_NX_SHAFTS", true},
    {"HeatHaze", "TTT2_NX_HAZE", true},       {"Weather", "TTT2_NX_WEATHER", true},
    {"PerformanceHUD", "TTT2_NX_HUD", true},  {"SelectScreenWelcome", "TTT2_NX_SELECT_WELCOME", true},
    {"StartupGoodMorning", "TTT2_NX_STARTUP_GOOD_MORNING", true},
    {"QuickMenu", "TTT2_NX_QUICK_MENU", true}, {"DebugMenu", "TTT2_NX_DEBUG_MENU", true},
    {"AutoProfile", "TTT2_NX_AUTO_PROFILE", true}, // G228
    {"Language", "TTT2_NX_LANGUAGE", false},
    {"PlayerName", "TTT2_NX_PLAYER_NAME_MODE", false},
    {"PlayerUsername", "TTT2_NX_PLAYER_USERNAME", false, true},
    {"Rumble", "TTT2_NX_RUMBLE", true},
};
constexpr size_t kProfileKeys = 9; // G228: Resolution .. Weather (+ GSR1), the keys [docked] and [handheld] take

// As the last console QA (qa-v5, G193c), without its diagnostics.
constexpr const char *kReleaseDefaults[][2] = {
    {"TTT2_GPU", "deko3d"},           {"TTT2_NX_HOST_VSYNC", "1"},   {"TTT2_NX_MANA_VSYNC_CLOCK", "1"},
    {"TTT2_NX_FEEDBACK_COPY", "ps"},  {"TTT2_NX_RES", "720"},        {"TTT2_NX_SHADOWS", "full"},
    {"TTT2_NX_FXAA", "1"},            {"TTT2_NX_BLOOM", "1"},        {"TTT2_NX_DOF", "1"},
    {"TTT2_NX_SHAFTS", "1"},          {"TTT2_NX_HAZE", "1"},         {"TTT2_NX_WEATHER", "0"},
    {"TTT2_NX_HUD", "0"},             {"TTT2_NX_SELECT_WELCOME", "1"}, {"TTT2_NX_STARTUP_GOOD_MORNING", "1"},
    {"TTT2_NX_QUICK_MENU", "1"},
    {"TTT2_NX_DEBUG_MENU", "0"},     {"TTT2_NX_STATS", "0"}, // G218
    {"TTT2_NX_AUTO_PROFILE", "1"}, // G228
    {"TTT2_NX_LANGUAGE", "auto"},
    {"TTT2_NX_PLAYER_NAME_MODE", "auto"},
    {"TTT2_NX_PLAYER_USERNAME", ""},
    {"TTT2_NX_RUMBLE", "1"},
};
// G228: the handheld profile's own defaults, only where neither [handheld] nor [game]/[dev] set that key.
constexpr const char *kHandheldDefaults[][3] = {
    {"TTT2_NX_HANDHELD_RES", "TTT2_NX_RES", "540"},
};

constexpr const char *kDefaultSettings =
    "# ============================================================================\n"
    "#  Tekken Tag Tournament 2 for Switch (ttt2-nx): settings\n"
    "# ============================================================================\n"
    "# This file is read when the game starts: edit it with any text editor, save\n"
    "# it and start the game again. Lines that begin with # are comments.\n"
    "# Values are not case sensitive. Delete the file to get all the defaults back\n"
    "# (it is written again on the next start).\n"
    "#\n"
    "# QUICK MENU: in game, hold R3 (click the right stick) and press Minus to try\n"
    "# the graphics options live. What you change there is NOT saved: the next\n"
    "# time the game starts it uses the values written in this file.\n"
    "\n"
    "# ----------------------------------------------------------------------------\n"
    "#  [game]  General options\n"
    "# ----------------------------------------------------------------------------\n"
    "[game]\n"
    "\n"
    "# Use one graphics profile when the console is docked ([docked] below) and\n"
    "# another one in handheld mode ([handheld] below). The profile changes by\n"
    "# itself when you dock or undock the console, even in the middle of a game.\n"
    "#   on  = automatic (default)\n"
    "#   off = always use [docked]\n"
    "AutoProfile=on\n"
    "\n"
    "# Game language.\n"
    "#   auto = match the Switch system language (default)\n"
    "#   en, es, fr, de, it, ru, ja, ko, nl, pt, zhs, zht = force a language\n"
    "Language=auto\n"
    "\n"
    "# Player profile name shown in Player Information and menus.\n"
    "#   auto   = use your Switch user profile (prompts profile selector if needed)\n"
    "#   manual = use PlayerUsername below without showing the profile selector\n"
    "PlayerName=auto\n"
    "PlayerUsername=\"\"\n"
    "\n"
    "# Controller vibration (HD Rumble). Also respects the in-game Rumble option.\n"
    "#   on / off (default: on)\n"
    "Rumble=on\n"
    "\n"
    "# Show the FPS and timing strip at the top of the screen.\n"
    "#   on / off (default: off)\n"
    "PerformanceHUD=off\n"
    "\n"
    "# The announcer says \"Welcome\" on the character select screen.\n"
    "#   on / off (default: on)\n"
    "SelectScreenWelcome=on\n"
    "\n"
    "# The announcer says \"Good morning\" when the game starts.\n"
    "#   on / off (default: on)\n"
    "StartupGoodMorning=on\n"
    "\n"
    "# The R3 + Minus quick menu described at the top of this file.\n"
    "#   on / off (default: on)\n"
    "QuickMenu=on\n"
    "\n"
    "# The full development menu, opened with R3 + Minus too. For testing only.\n"
    "#   on / off (default: off)\n"
    "DebugMenu=off\n"
    "\n"
    "# ----------------------------------------------------------------------------\n"
    "#  [docked]  Graphics when the console is in its dock (TV)\n"
    "# ----------------------------------------------------------------------------\n"
    "[docked]\n"
    "\n"
    "# Internal rendering resolution. Lower is faster, higher is sharper.\n"
    "#   auto, 360, 480, 540, 720, 900 or 1080 (default: 720)\n"
    "Resolution=720\n"
    "\n"
    "# Shadow quality.\n"
    "#   full  = best quality (default)\n"
    "#   half  = updated 30 times per second\n"
    "#   low   = low resolution (256 px)\n"
    "#   chars = fighters only\n"
    "#   off   = no shadows\n"
    "Shadows=full\n"
    "\n"
    "# Anti-aliasing: smooths jagged edges.     on / off (default: on)\n"
    "FXAA=on\n"
    "\n"
    "# Snapdragon GSR 1 upscaler (sharpens <720p). on / off (default: off)\n"
    "GSR1=off\n"
    "\n"
    "# Glow around bright areas.                on / off (default: on)\n"
    "Bloom=on\n"
    "\n"
    "# Blur of the distant background.          on / off (default: on)\n"
    "DepthOfField=on\n"
    "\n"
    "# Light beams.                             on / off (default: on)\n"
    "LightShafts=on\n"
    "\n"
    "# Heat haze distortion.                    on / off (default: on)\n"
    "HeatHaze=on\n"
    "\n"
    "# Weather particles.                       on / off (default: off)\n"
    "Weather=off\n"
    "\n"
    "# ----------------------------------------------------------------------------\n"
    "#  [handheld]  Graphics when the console is used as a handheld\n"
    "#  The same options as [docked]; only the resolution default is lower.\n"
    "# ----------------------------------------------------------------------------\n"
    "[handheld]\n"
    "Resolution=540\n"
    "Shadows=full\n"
    "FXAA=on\n"
    "GSR1=off\n"
    "Bloom=on\n"
    "DepthOfField=on\n"
    "LightShafts=on\n"
    "HeatHaze=on\n"
    "Weather=off\n";

std::string lowered(std::string v) {
  for (char &c : v)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return v;
}

} // namespace

__attribute__((constructor(101))) void read_dev_settings() {
  std::FILE *file = std::fopen(kSettingsPath, "r");
  if (!file) {
    if (std::FILE *out = std::fopen(kSettingsPath, "w")) {
      std::fputs(kDefaultSettings, out);
      std::fclose(out);
      dev_report() += "ttt2: nx: settings.ini written with the defaults (G204)\n";
    }
    file = std::fopen(kSettingsPath, "r");
  }
  std::vector<std::pair<std::string, std::string>> dev_lines;
  if (file) {
    char buffer[4096]; // TTT2_INPUT_SCRIPT lines are long
    enum { kNone, kGame, kDev, kDocked, kHandheld } section = kNone;
    while (std::fgets(buffer, sizeof buffer, file)) {
      std::string line = buffer;
      while (!line.empty() && (line.back() == '\n' || line.back() == '\r' ||
                               line.back() == ' ' || line.back() == '\t'))
        line.pop_back();
      if (line.empty() || line[0] == '#' || line[0] == ';')
        continue;
      if (line[0] == '[') {
        section = line == "[dev]"        ? kDev
                  : line == "[game]"     ? kGame
                  : line == "[docked]"   ? kDocked
                  : line == "[handheld]" ? kHandheld
                                         : kNone;
        continue;
      }
      const char *sname = section == kDocked ? "[docked]" : section == kHandheld ? "[handheld]" : "[game]";
      const size_t eq = line.find('=');
      if (section == kNone || eq == std::string::npos)
        continue;
      std::string name = line.substr(0, eq), value = line.substr(eq + 1);
      while (!name.empty() && (name.back() == ' ' || name.back() == '\t'))
        name.pop_back();
      while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
        value.erase(value.begin());
      if (section == kDev) {
        dev_lines.emplace_back(name, value);
        continue;
      }
      const bool profile = section == kDocked || section == kHandheld;
      const GameKey *key = nullptr;
      for (size_t i = 0; i < (profile ? kProfileKeys : std::size(kGameKeys)); ++i)
        if (lowered(name) == lowered(kGameKeys[i].key))
          key = &kGameKeys[i];
      if (!key) {
        dev_report() += "ttt2: nx: settings.ini: " + std::string(sname) + " " + name + " is not a setting, ignored\n";
        continue;
      }
      std::string env = key->keep_case ? value : lowered(value);
      if (key->keep_case && env.size() >= 2 && env.front() == '"' && env.back() == '"') {
        env = env.substr(1, env.size() - 2);
      }
      if (key->on_off) {
        if (env == "on" || env == "yes" || env == "true" || env == "1")
          env = "1";
        else if (env == "off" || env == "no" || env == "false" || env == "0")
          env = "0";
        else {
          dev_report() += "ttt2: nx: settings.ini: " + std::string(sname) + " " + name + "=" + value +
                          ": not on/off, ignored\n";
          continue;
        }
      }
      // G228: a profile's key is TTT2_NX_DOCKED_X / TTT2_NX_HANDHELD_X for [game]'s TTT2_NX_X.
      const std::string var = !profile ? std::string(key->env)
                                       : std::string(section == kDocked ? "TTT2_NX_DOCKED_" : "TTT2_NX_HANDHELD_") +
                                             (key->env + std::strlen("TTT2_NX_"));
      setenv(var.c_str(), env.c_str(), 1);
      dev_report() += "ttt2: nx: " + std::string(sname) + " " + key->key + "=" + value + " (" + var + "=" + env + ")\n";
    }
    std::fclose(file);
  }
  for (const auto &[name, value] : dev_lines) {
    setenv(name.c_str(), value.c_str(), 1);
    dev_report() += "ttt2: nx: [dev] " + name + "=" + value + "\n";
  }
  for (const auto &d : kHandheldDefaults)
    if (!std::getenv(d[1]))
      setenv(d[0], d[2], 0); // G228: before kReleaseDefaults sets the common key
  for (const auto &d : kReleaseDefaults)
    setenv(d[0], d[1], 0); // only where settings.ini said nothing
}

uint32_t guest_strdup(const char *text) {
  const uint32_t address =
      cafe::system_alloc(static_cast<uint32_t>(std::strlen(text) + 1));
  std::memcpy(cafe::guest_pointer(address), text, std::strlen(text) + 1);
  return address;
}

void init_data_imports() {
  for (size_t i = 0; i < cafe_guest_import_count; ++i) {
    const cafe::GuestImport &import = cafe_guest_imports[i];
    if (!import.is_data)
      continue;
    if (const cafe::DataExport *data =
            cafe::find_data_export(import.module, import.name)) {
      data->initialize(import.address);
    } else {
      std::fprintf(stderr, "ttt2: warning: data import %s:%s is not provided\n",
                   import.module, import.name);
    }
  }
}

// Start-up steps with their time, to see where a start stalls. While a step
// lasts over 15 s, a watchdog samples where the main thread is (paused for a
// moment, svcGetThreadContext3, as t5dr-nx's profiler does) and logs the PC and
// LR as ttt2-nx.elf offsets: aarch64-none-elf-addr2line -f -C -i -e
// ttt2-nx.elf.
std::atomic<uint64_t> g_stage_tick{0};
std::atomic<const char *> g_stage_name{nullptr};
Handle g_main_thread = INVALID_HANDLE;
alignas(0x1000) uint8_t g_watchdog_stack[0x8000];
Thread g_watchdog;

void watchdog(void *) {
  for (;;) {
    svcSleepThread(5'000'000'000);
    const char *name = g_stage_name.load();
    if (!name)
      return; // start-up finished
    const double seconds =
        double(armGetSystemTick() - g_stage_tick.load()) / 19200000.0;
    if (seconds < 15)
      continue;
    uint64_t pc[4] = {}, lr[4] = {};
    Result pause_rc = 0, context_rc = 0;
    for (int i = 0; i < 4; ++i) {
      pause_rc = svcSetThreadActivity(g_main_thread, ThreadActivity_Paused);
      if (R_FAILED(pause_rc))
        break;
      ThreadContext ctx{};
      context_rc = svcGetThreadContext3(&ctx, g_main_thread);
      svcSetThreadActivity(g_main_thread, ThreadActivity_Runnable);
      if (R_SUCCEEDED(context_rc))
        pc[i] = ctx.pc.x, lr[i] = ctx.lr;
      svcSleepThread(50'000'000);
    }
    // Not through stderr: the main thread may be stuck holding its lock.
    // snprintf takes no FILE lock.
    char line[512];
    int n = std::snprintf(
        line, sizeof line,
        "%s for %.0f s (pause 0x%X, context 0x%X); main thread at", name,
        seconds, pause_rc, context_rc);
    for (int i = 0; i < 4 && n > 0 && n < int(sizeof line); ++i) {
      n += std::snprintf(
          line + n, sizeof line - n, " pc +0x%llX lr +0x%llX;",
          static_cast<unsigned long long>(cafe::host::nx::elf_offset(pc[i])),
          static_cast<unsigned long long>(cafe::host::nx::elf_offset(lr[i])));
    }
    if (n > 0 && n < int(sizeof line) - 1)
      line[n++] = '\n';
    const int fd = open("sdmc:/switch/ttt2-nx/logs/console logs/watchdog.log",
                        O_WRONLY | O_CREAT | O_APPEND, 0666);
    if (fd >= 0) {
      write(fd, line, n);
      close(fd);
      fsdevCommitDevice("sdmc");
    }
  }
}

void stage(const char *name) {
  static const uint64_t start = armGetSystemTick();
  const uint64_t now = armGetSystemTick();
  std::fprintf(stderr, "ttt2: nx: %.3f s: %s\n",
               double(now - start) / 19200000.0, name ? name : "start-up done");
  g_stage_tick = now;
  g_stage_name = name;
  if (name && g_main_thread == INVALID_HANDLE) {
    g_main_thread = threadGetCurHandle();
    // above the main thread, on another core
    Result rc = threadCreate(&g_watchdog, watchdog, nullptr, g_watchdog_stack,
                             sizeof g_watchdog_stack, 0x2A, 1);
    if (R_SUCCEEDED(rc))
      rc = threadStart(&g_watchdog);
    std::fprintf(
        stderr, "ttt2: nx: start-up watchdog: 0x%X (main thread handle 0x%X)\n",
        rc, g_main_thread);
  }
}

// The heartbeat (F1.3): every 10 s, the clocks the console really runs at
// (sys-clk's are only a request) and the CPU every thread used, each guest
// thread named "OSThread address/guest core" (the core it runs on). A thread's
// CPU is svcGetInfo(InfoType_ThreadTickCount), registered once per thread
// (t5dr-nx's double count: LECCIONES.md section 2).
void heartbeat() {
  ClkrstSession cpu{}, gpu{}, emc{};
  const bool clocks =
      R_SUCCEEDED(clkrstInitialize()) &&
      R_SUCCEEDED(clkrstOpenSession(&cpu, PcvModuleId_CpuBus, 3)) &&
      R_SUCCEEDED(clkrstOpenSession(&gpu, PcvModuleId_GPU, 3)) &&
      R_SUCCEEDED(clkrstOpenSession(&emc, PcvModuleId_EMC, 3));
  cafe::thread_cpu_report(); // starts the first window now
  cafe::host::nx::log_core_setup();
  cafe::host::nx::core_report();
  u64 hud_last_tick = armGetSystemTick();
  u64 hud_last_idle[4] = {};
  int tick_1s = 0, tick_log = 0;
  uint64_t skip_last = 0;
  int hud_log_s = 2; // G153
  if (const char *v = std::getenv("TTT2_NX_HUD_LOG"))
    hud_log_s = std::atoi(v) < 0 ? 0 : std::atoi(v);
  std::fprintf(stderr, "ttt2: nx: HUD and switches logged every %d s (TTT2_NX_HUD_LOG; 0: at 5 s and every 10 s)\n",
               hud_log_s);
  for (;;) {
    svcSleepThread(1'000'000'000);
    u32 cpu_hz = 0, gpu_hz = 0, emc_hz = 0;
    if (clocks) {
      clkrstGetClockRate(&cpu, &cpu_hz);
      clkrstGetClockRate(&gpu, &gpu_hz);
      clkrstGetClockRate(&emc, &emc_hz);
    }
    auto &ds = cafe::host::nx::debug_state();
    ds.cpu_mhz.store(cpu_hz / 1000000, std::memory_order_relaxed);
    ds.gpu_mhz.store(gpu_hz / 1000000, std::memory_order_relaxed);
    ds.emc_mhz.store(emc_hz / 1000000, std::memory_order_relaxed);
    u64 mem_used = 0, mem_total = 0;
    svcGetInfo(&mem_used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0);
    svcGetInfo(&mem_total, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0);
    ds.ram_used_mb.store(static_cast<uint32_t>(mem_used >> 20),
                         std::memory_order_relaxed);
    ds.ram_total_mb.store(static_cast<uint32_t>(mem_total >> 20),
                          std::memory_order_relaxed);
    // Sample per-core busy % for HUD (1 s window).
    {
      s32 pref = 0;
      u64 old_mask = 0;
      svcGetThreadCoreMask(&pref, &old_mask, CUR_THREAD_HANDLE);
      const uint64_t allowed = cafe::host::nx::process_core_mask();
      const u64 now = armGetSystemTick();
      const double elapsed =
          hud_last_tick ? static_cast<double>(now - hud_last_tick) : 0.0;
      for (int c = 0; c < 4; ++c) {
        if (((allowed >> c) & 1) == 0) {
          if (c == 3)
            ds.core_pct[3].store(-1, std::memory_order_relaxed);
          continue;
        }
        u64 idle = 0;
        if (R_SUCCEEDED(svcSetThreadCoreMask(CUR_THREAD_HANDLE, c, 1u << c)) &&
            R_SUCCEEDED(svcGetInfo(&idle, InfoType_IdleTickCount,
                                   INVALID_HANDLE, UINT64_MAX))) {
          if (elapsed > 0 && hud_last_idle[c] != 0) {
            const double busy =
                100.0 *
                (1.0 - static_cast<double>(idle - hud_last_idle[c]) / elapsed);
            ds.core_pct[c].store(
                static_cast<int>(busy < 0 ? 0
                                          : (busy > 100 ? 100 : busy + 0.5)),
                std::memory_order_relaxed);
          }
          hud_last_idle[c] = idle;
        }
      }
      hud_last_tick = now;
      svcSetThreadCoreMask(CUR_THREAD_HANDLE, pref, static_cast<u32>(old_mask));
    }
    ++tick_1s;
    ++tick_log;
    // G153: every TTT2_NX_HUD_LOG seconds (default 2; 0: as before, at 5 s and every 10 s) the HUD's metrics and
    // every debug-menu switch, so that a change made live (logged as "ttt2: live:") can be read against them.
    // FPS, draws and GPU are the renderer's last 0.5 s window; skipped = Skip PS draws per second since the last line.
    // G218: the HUD line and the 10 s report only with TTT2_NX_STATS=1 (the sampling above feeds the HUD).
    const bool stats = cafe::host::nx::stats_log_enabled();
    if (stats && (hud_log_s > 0 ? tick_log >= hud_log_s : (tick_1s == 5 || tick_1s >= 10))) {
      const int c3 = ds.core_pct[3].load(std::memory_order_relaxed);
      char c3_buf[16] = "";
      if (c3 >= 0)
        std::snprintf(c3_buf, sizeof c3_buf, " C3:%d%%", c3);
      char switches[512];
      cafe::host::nx::live_switch_summary(switches, sizeof switches);
      const uint64_t skipped = ds.skip_ps_draws.load(std::memory_order_relaxed);
      const double skipped_s =
          static_cast<double>(skipped - skip_last) / (tick_log ? tick_log : 1);
      skip_last = skipped;
      tick_log = 0;
      std::fprintf(stderr,
                   "ttt2: hud: FPS:%.1f | Draws:%u (rec:%.1fms) | %ux%u | "
                   "GPU:%.1fms (idle:%.1fms) | "
                   "CPU C0:%d%% C1:%d%% C2:%d%%%s | CLK:%u/%u/%u MHz | "
                   "RAM:%u/%u MiB | skipped %.0f/s | %s\n",
                   ds.fps_x10.load(std::memory_order_relaxed) / 10.0f,
                   ds.draws_per_frame.load(std::memory_order_relaxed),
                   ds.rec_us_x10.load(std::memory_order_relaxed) / 10000.0f,
                   ds.scene_w.load(std::memory_order_relaxed),
                   ds.scene_h.load(std::memory_order_relaxed),
                   ds.gpu_busy_us.load(std::memory_order_relaxed) / 1000.0f,
                   ds.gpu_idle_us.load(std::memory_order_relaxed) / 1000.0f,
                   ds.core_pct[0].load(std::memory_order_relaxed),
                   ds.core_pct[1].load(std::memory_order_relaxed),
                   ds.core_pct[2].load(std::memory_order_relaxed), c3_buf,
                   cpu_hz / 1000000, gpu_hz / 1000000, emc_hz / 1000000,
                   ds.ram_used_mb.load(std::memory_order_relaxed),
                   ds.ram_total_mb.load(std::memory_order_relaxed), skipped_s,
                   switches);
    }
    if (tick_1s < 10)
      continue;
    tick_1s = 0;
    if (!stats)
      continue;
    std::fprintf(stderr,
                 "ttt2: nx: clocks CPU %u MHz, GPU %u MHz, memory %u MHz\n",
                 cpu_hz / 1000000, gpu_hz / 1000000, emc_hz / 1000000);
    std::fprintf(stderr, "ttt2: cpu: %s\n",
                 cafe::thread_cpu_report(12).c_str());
    std::fprintf(stderr, "ttt2: nx: %s\n",
                 cafe::host::nx::core_report().c_str()); // F1.7
    cafe::host::nx::log_heap(); // S3-V
  }
}

[[noreturn]] void quit(int code) {
  cafe::host::nx::input_stop_rumble();
  std::fprintf(stderr, "ttt2: nx: exit %d\n", code);
  cafe::host::nx::flush_and_commit_log();
  // Not exit(): guest threads still run; Horizon tears the process down whole.
  svcExitProcess();
}

// Wii U Cafe OS cafe.language values:
// 0=JA, 1=EN, 2=FR, 3=DE, 4=IT, 5=ES, 6=ZHS, 7=KO, 8=NL, 9=PT, 10=RU, 11=ZHT.
void init_system_language() {
  static constexpr const char *kLangNames[] = {
      "ja", "en", "fr", "de", "it", "es", "zhs", "ko", "nl", "pt", "ru", "zht"};
  const char *env = std::getenv("TTT2_NX_LANGUAGE");
  std::string cfg = env ? lowered(env) : "auto";
  if (cfg != "auto" && !cfg.empty()) {
    struct Map { const char *name; uint32_t id; };
    static constexpr Map kMap[] = {
        {"ja", 0},  {"jp", 0},   {"japanese", 0},
        {"en", 1},  {"english", 1},
        {"fr", 2},  {"french", 2},
        {"de", 3},  {"german", 3},
        {"it", 4},  {"italian", 4},
        {"es", 5},  {"spanish", 5},
        {"zhs", 6}, {"zhcn", 6},
        {"ko", 7},  {"korean", 7},
        {"nl", 8},  {"dutch", 8},
        {"pt", 9},  {"portuguese", 9},
        {"ru", 10}, {"russian", 10},
        {"zht", 11}, {"zhtw", 11},
    };
    for (const auto &m : kMap) {
      if (cfg == m.name) {
        cafe::os::set_system_language(m.id);
        std::fprintf(stderr, "ttt2: nx: language: %s (cafe.language=%u, manual)\n",
                     kLangNames[m.id], m.id);
        return;
      }
    }
    std::fprintf(stderr, "ttt2: nx: language: unknown '%s', falling back to auto\n",
                 cfg.c_str());
  }
  uint32_t cafe_lang = 1; // English fallback
  u64 lang_code = 0;
  SetLanguage sys_lang = SetLanguage_ENUS;
  Result rc = setInitialize();
  if (R_SUCCEEDED(rc)) {
    rc = setGetSystemLanguage(&lang_code);
    if (R_SUCCEEDED(rc))
      rc = setMakeLanguage(lang_code, &sys_lang);
    setExit();
  }
  if (R_SUCCEEDED(rc)) {
    switch (sys_lang) {
    case SetLanguage_JA: cafe_lang = 0; break;
    case SetLanguage_ENUS:
    case SetLanguage_ENGB: cafe_lang = 1; break;
    case SetLanguage_FR:
    case SetLanguage_FRCA: cafe_lang = 2; break;
    case SetLanguage_DE: cafe_lang = 3; break;
    case SetLanguage_IT: cafe_lang = 4; break;
    case SetLanguage_ES:
    case SetLanguage_ES419: cafe_lang = 5; break;
    case SetLanguage_ZHHANS:
    case SetLanguage_ZHCN: cafe_lang = 6; break;
    case SetLanguage_KO: cafe_lang = 7; break;
    case SetLanguage_NL: cafe_lang = 8; break;
    case SetLanguage_PT:
    case SetLanguage_PTBR: cafe_lang = 9; break;
    case SetLanguage_RU: cafe_lang = 10; break;
    case SetLanguage_ZHHANT:
    case SetLanguage_ZHTW: cafe_lang = 11; break;
    default: cafe_lang = 1; break;
    }
  }
  cafe::os::set_system_language(cafe_lang);
  std::fprintf(stderr,
               "ttt2: nx: language: %s (cafe.language=%u, switch SetLanguage=%d, rc=0x%X)\n",
               kLangNames[cafe_lang], cafe_lang, static_cast<int>(sys_lang), rc);
}

// Keep printable ASCII (transliterating common Latin-1 UTF-8 accents) and cap at 16 chars
// (the title's NNID/profile name buffer is 17 bytes including NUL).
std::string sanitize_player_name(const std::string &raw) {
  std::string out;
  out.reserve(16);
  for (size_t i = 0; i < raw.size() && out.size() < 16; ++i) {
    const unsigned char c = static_cast<unsigned char>(raw[i]);
    if (c >= 0x20 && c <= 0x7E) {
      out.push_back(static_cast<char>(c));
    } else if (c == 0xC3 && i + 1 < raw.size()) {
      const unsigned char n = static_cast<unsigned char>(raw[++i]);
      char mapped = 0;
      if (n >= 0x80 && n <= 0x85) mapped = 'A';
      else if (n == 0x87) mapped = 'C';
      else if (n >= 0x88 && n <= 0x8B) mapped = 'E';
      else if (n >= 0x8C && n <= 0x8F) mapped = 'I';
      else if (n == 0x91) mapped = 'N';
      else if (n >= 0x92 && n <= 0x96) mapped = 'O';
      else if (n >= 0x99 && n <= 0x9C) mapped = 'U';
      else if (n >= 0xA0 && n <= 0xA5) mapped = 'a';
      else if (n == 0xA7) mapped = 'c';
      else if (n >= 0xA8 && n <= 0xAB) mapped = 'e';
      else if (n >= 0xAC && n <= 0xAF) mapped = 'i';
      else if (n == 0xB1) mapped = 'n';
      else if (n >= 0xB2 && n <= 0xB6) mapped = 'o';
      else if (n >= 0xB9 && n <= 0xBC) mapped = 'u';
      if (mapped) out.push_back(mapped);
    }
  }
  while (!out.empty() && out.front() == ' ') out.erase(out.begin());
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

bool init_player_profile() {
  const char *mode_env = std::getenv("TTT2_NX_PLAYER_NAME_MODE");
  const std::string mode = mode_env ? lowered(mode_env) : "auto";
  if (mode == "manual") {
    const char *user_env = std::getenv("TTT2_NX_PLAYER_USERNAME");
    const std::string name = sanitize_player_name(user_env ? user_env : "");
    if (!name.empty()) {
      cafe::os::set_player_name(name.c_str());
      std::fprintf(stderr, "ttt2: nx: player profile: '%s' (manual)\n", name.c_str());
    } else {
      std::fprintf(stderr, "ttt2: nx: player profile: manual mode with empty PlayerUsername, keeping default\n");
    }
    return true;
  }

  Result rc = accountInitialize(AccountServiceType_Application);
  if (R_FAILED(rc)) {
    std::fprintf(stderr, "ttt2: nx: player profile: accountInitialize failed 0x%X, keeping default\n", rc);
    return true;
  }
  const char *source = "none";
  AccountUid uid{};
  rc = accountGetPreselectedUser(&uid);
  if (R_SUCCEEDED(rc) && accountUidIsValid(&uid)) {
    source = "preselected";
  } else {
    if (!appletMainLoop()) {
      std::fprintf(stderr, "ttt2: nx: player profile: applet closing before selector, exiting cleanly\n");
      accountExit();
      return false;
    }
    std::fflush(stderr);
    PselUserSelectionSettings psel{};
    Result psel_rc = pselShowUserSelector(&uid, &psel);
    if (!appletMainLoop()) {
      std::fprintf(stderr, "ttt2: nx: player profile: applet closed during selector, exiting cleanly\n");
      accountExit();
      return false;
    }
    if (R_SUCCEEDED(psel_rc) && accountUidIsValid(&uid)) {
      source = "selector";
    } else {
      std::fprintf(stderr, "ttt2: nx: player profile: selector cancelled (rc=0x%X), keeping default\n", psel_rc);
      accountExit();
      return true;
    }
  }

  std::string final_name;
  if (accountUidIsValid(&uid)) {
    AccountProfile profile{};
    if (R_SUCCEEDED(accountGetProfile(&profile, uid))) {
      AccountProfileBase base{};
      if (R_SUCCEEDED(accountProfileGet(&profile, nullptr, &base))) {
        base.nickname[sizeof(base.nickname) - 1] = '\0';
        final_name = sanitize_player_name(base.nickname);
      }
      accountProfileClose(&profile);
    }
  }
  accountExit();

  if (!final_name.empty()) {
    cafe::os::set_player_name(final_name.c_str());
    std::fprintf(stderr, "ttt2: nx: player profile: '%s' (%s)\n", final_name.c_str(), source);
  } else {
    std::fprintf(stderr, "ttt2: nx: player profile: no usable nickname (%s), keeping default\n", source);
  }
  return true;
}

} // namespace

int main(int, char **) {
  using namespace cafe;
  open_log();
  host::nx::install_crash_handler();
  host::nx::debug_menu_init();
  std::fputs(dev_report().c_str(), stderr);
  init_system_language();
  if (!init_player_profile()) {
    std::fprintf(stderr, "ttt2: nx: exit 0\n");
    host::nx::flush_and_commit_log();
    return 0;
  }
  start_log_flusher();
  host::nx::ensure_forwarder_npdm();
  host::nx::log_core_setup();
  // P2: official Horizon handheld GPU boost (460.8 MHz GPU / 1331.2 MHz RAM
  // instead of 307.2 MHz, no OC).
  if (const char *v = std::getenv("TTT2_NX_HANDHELD_BOOST");
      !v || std::strcmp(v, "0") != 0) {
    Result rc = apmInitialize();
    if (R_SUCCEEDED(rc)) {
      rc = apmSetPerformanceConfiguration(ApmPerformanceMode_Normal,
                                          0x92220008u);
      apmExit();
    }
    std::fprintf(
        stderr,
        "ttt2: nx: handheld official GPU 460.8 MHz (apm 0x92220008): 0x%X\n",
        rc);
  }
  setenv("TTT2_GPU", "null",
         0); // [dev] TTT2_GPU=deko3d chooses the deko3d renderer (F2.2)

  const std::string root = kRoot;
  vfs::open_game(root + "/game");
  make_dirs(root + "/save");
  vfs::set_save_root(root + "/save");
  const auto rpx = vfs::read_whole("/vol/code/Tekken.rpx");
  if (!rpx)
    fatal("no code/Tekken.rpx under %s/game", kRoot);

  stage("reserve_guest_memory");
  reserve_guest_memory();
  init_system_heap();
  const LoadedImage image = load_image(*rpx);
  build_dispatch_table();
  os::init_heaps(image.data_end);
  std::fprintf(
      stderr, "ttt2: nx: guest memory committed %llu MiB\n",
      static_cast<unsigned long long>(host::nx::committed_guest_bytes() >> 20));
  stage("init_data_imports");
  init_data_imports();
  stage("title::prepare_presentation");
  title::prepare_presentation();
  stage("title::prepare_controllers");
  title::prepare_controllers();
  stage("title::prepare_roster");
  title::prepare_roster();
  stage("title::prepare_solo_ghost_battle");
  title::prepare_solo_ghost_battle();
  stage(nullptr);
  std::fprintf(
      stderr,
      "ttt2: loaded image, entry 0x%08X, %zu/%zu guest entries compiled\n",
      image.entry_point, cafe_program_info.compiled_entries,
      cafe_program_info.total_entries);

  const uint32_t guest_argv = system_alloc(8);
  *reinterpret_cast<uint32_t *>(guest_pointer(guest_argv)) =
      __builtin_bswap32(guest_strdup("Tekken.rpx"));
  host::open_audio();
  std::thread(heartbeat).detach();
  host::nx::ft_start_from_env();      // S2-J: TTT2_NX_FRAME_TRACE=<start
                                      // s>:<seconds>

  // The title runs beside the process's main thread, which keeps the applet's
  // messages (HOME, exit) moving.
  std::atomic<bool> finished{false};
  std::atomic<int> result{0};
  std::thread title([&] {
    result =
        os::run_main_thread(image.entry_point, 1, guest_argv, image.stack_size,
                            image.sda_base, image.sda2_base);
    finished = true;
  });
  title.detach();
  host::nx::input_init();
  while (appletMainLoop() && !finished) {
    host::nx::input_poll();
    svcSleepThread(4'000'000);
  }
  quit(finished ? result.load() : 0);
}
