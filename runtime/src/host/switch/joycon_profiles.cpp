// G202 (Joy-Con fase 2): Single Joy-Con button profiles P1-P4, apart from the whole controller's (nx/docs/DISENO-JOYCON-FASE2.md).
//
// The title keeps CONTROLLER SETUP's buttons in its save object (.BIN 00 of SAVE.DAT, +0x50): 15 tables of 32 big-endian
// words, 3 per player (TYPE A, B, C: P1 0-2, P2 3-5, P3 6-8, P4 9-11), then 3 identity tables (word i = 1 << i). Word i
// is the action of the button with VPAD bit 1 << i: LP 0x1000, RP 0x2000, LK 0x4000, RK 0x8000, TAG 0x10, SHIFT 0x20,
// OFF 0 (several joined by or). In guest memory the block is at 0x12CF50F0 (G201b, Ryujinx; MEM2 is scanned for it
// when it is not there). A single Joy-Con held sideways (G198) gives L (SL), R (SR) and A/B/X/Y by position.
//
// While a player's controller is a single Joy-Con, their three tables hold their Single Joy-Con profile: SL, SR and
// the four face buttons from the profile, ZL, ZR and the R stick OFF, the L stick MOVEMENT (G203), the rest (directions,
// + and -) as the player's own. When the controller is whole again, the player's own tables come back. Changes made in
// CONTROLLER SETUP with the Joy-Con go to the profile (and to joycon_profiles.ini); the title's save is written with the
// player's own tables (its encryption, sub_05687E34, is hooked: the plain text is patched just before it).
// TTT2_NX_JOYCON_PROFILES=0: off. [dev] TTT2_NX_JOYCON_FORCE=<mask of slots>: those players count as on a Joy-Con
// (Ryujinx tests). TTT2_NX_JOYCON_DIAG=1: the GamePad fighter's raw and translated buttons in the log (Practice).

#include "host/switch/joycon_profiles.h"

#include "cafe/ppc_ops.h"
#include "cafe/runtime.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace cafe::host::nx {
namespace {

constexpr uint32_t kTable = 0x80, kWords = 32, kPlayers = 4, kTypes = 3;
constexpr uint32_t kKnownBlock = 0x12CF50F0;
constexpr const char* kIniPath = "sdmc:/switch/ttt2-nx/joycon_profiles.ini";

// Words of a table (VPAD bit numbers).
constexpr int kWordR = 4, kWordL = 5, kWordZR = 6, kWordZL = 7, kWordY = 12, kWordX = 13, kWordB = 14, kWordA = 15;
constexpr int kWordClickR = 17, kWordClickL = 18;
// G203: each stick's cell in CONTROLLER SETUP is its click and its four directions (title's own layout, tanda g202:
// TYPE A's R stick TAG = word 17 and words 24-27 at 0x10; the user's P2 L stick MOVEMENT = word 18 at 0xF00 and words
// 20-23 at 0x200, 0x100, 0x800, 0x400). On a single Joy-Con the L stick is MOVEMENT and the R stick OFF, always.
constexpr int kWordLStickDirs = 20, kWordRStickDirs = 24;
constexpr uint32_t kMovementClick = 0xF00;
constexpr uint32_t kMovementDirs[4] = {0x200, 0x100, 0x800, 0x400};
// The words no cell of CONTROLLER SETUP changes (the same in every table of every save read so far, g199d-g202).
constexpr bool editable(int w) { return (w >= 4 && w <= 7) || (w >= 12 && w <= 15) || w == 17 || w == 18 || (w >= 20 && w <= 27); }
constexpr uint32_t kLP = 0x1000, kRP = 0x2000, kLK = 0x4000, kRK = 0x8000, kTag = 0x10, kShift = 0x20;
constexpr uint32_t kActions = kLP | kRP | kLK | kRK | kTag | kShift;
constexpr uint32_t kNeeded = kLP | kRP | kLK | kRK | kTag; // the title will not leave CONTROLLER SETUP without them

using Table = std::array<uint32_t, kWords>;
using Tables = std::array<Table, kTypes>;

// A Single Joy-Con profile: SL, SR and the face buttons by position (held sideways).
struct Profile {
    uint32_t sl = kShift, sr = kTag, left = kLP, up = kRP, down = kLK, right = kRK;
    bool operator==(const Profile&) const = default;
};
struct Key {
    const char* name;
    uint32_t Profile::*field;
    int word;
};
constexpr Key kKeys[] = {{"SL", &Profile::sl, kWordL},           {"SR", &Profile::sr, kWordR},
                         {"FACE_LEFT", &Profile::left, kWordY},  {"FACE_UP", &Profile::up, kWordX},
                         {"FACE_DOWN", &Profile::down, kWordB},  {"FACE_RIGHT", &Profile::right, kWordA}};

bool valid(const Profile& p) {
    uint32_t all = 0;
    for (const Key& k : kKeys) {
        if (p.*k.field & ~kActions) return false;
        all |= p.*k.field;
    }
    return (all & kNeeded) == kNeeded;
}

Table build(const Profile& p, const Table& own) {
    Table t = own;
    for (const Key& k : kKeys) t[static_cast<size_t>(k.word)] = p.*k.field;
    t[kWordZR] = t[kWordZL] = 0;
    t[kWordClickR] = 0; // R stick: OFF
    for (int i = 0; i < 4; ++i) t[static_cast<size_t>(kWordRStickDirs + i)] = 0;
    t[kWordClickL] = kMovementClick; // L stick: MOVEMENT (G203; before, OFF: the user could not keep MOVEMENT)
    for (int i = 0; i < 4; ++i) t[static_cast<size_t>(kWordLStickDirs + i)] = kMovementDirs[i];
    return t;
}

// G203: a table as the title keeps it: the fixed words as in every save (identity: directions, +, -, ...) and LP, RP,
// LK, RK and TAG somewhere. A table that is not yet loaded (zeros: G202 console, 0x12CF4AF0 at 33 ms) is not one.
bool sane(const Table& t) {
    uint32_t all = 0;
    for (int w = 0; w < static_cast<int>(kWords); ++w) {
        if (editable(w)) all |= t[static_cast<size_t>(w)];
        else if (t[static_cast<size_t>(w)] != (1u << w)) return false;
    }
    return (all & kNeeded) == kNeeded;
}

// TYPE A, B, C as a new save has them (Ryujinx G202, and P4 of every console save): to mend a broken table.
Table preset(uint32_t type) {
    Table t{};
    for (uint32_t w = 0; w < kWords; ++w) t[w] = editable(static_cast<int>(w)) ? 0 : 1u << w;
    for (uint32_t w = 12; w <= 15; ++w) t[w] = 1u << w; // Y X B A: LP RP LK RK
    if (type == 0) t[kWordR] = kTag, t[kWordL] = kShift;
    if (type == 1) t[kWordL] = kTag, t[kWordZL] = kShift;
    if (type == 2) t[kWordR] = kTag, t[kWordZR] = kShift;
    if (type != 2) {
        t[kWordClickR] = kTag;
        for (int i = 0; i < 4; ++i) t[static_cast<size_t>(kWordRStickDirs + i)] = kTag;
    }
    return t;
}

Profile capture(const Table& t) {
    Profile p;
    for (const Key& k : kKeys) p.*k.field = t[static_cast<size_t>(k.word)];
    return p;
}

// ------------------------------------------------------------------ joycon_profiles.ini

std::string action_text(uint32_t v) {
    if (v == 0) return "OFF";
    std::string s;
    for (const auto& [bit, name] : {std::pair{kLP, "LP"}, {kRP, "RP"}, {kLK, "LK"}, {kRK, "RK"}, {kTag, "TAG"}, {kShift, "SHIFT"}}) {
        if (v & bit) s += (s.empty() ? "" : "+") + std::string(name);
    }
    return s;
}

bool parse_action(std::string text, uint32_t& out) {
    for (char& c : text) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    uint32_t v = 0;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t end = std::min(text.find('+', pos), text.size());
        std::string token = text.substr(pos, end - pos);
        token.erase(0, token.find_first_not_of(" \t"));
        token.erase(token.find_last_not_of(" \t\r\n") + 1);
        if (token == "LP") v |= kLP;
        else if (token == "RP") v |= kRP;
        else if (token == "LK") v |= kLK;
        else if (token == "RK") v |= kRK;
        else if (token == "TAG") v |= kTag;
        else if (token == "SHIFT") v |= kShift;
        else if (token != "OFF" && !token.empty()) return false;
        pos = end + 1;
    }
    out = v;
    return true;
}

std::array<Profile, kPlayers> load_profiles(bool& found) {
    std::array<Profile, kPlayers> profiles{};
    found = false;
    std::FILE* f = std::fopen(kIniPath, "r");
    if (!f) return profiles;
    found = true;
    std::array<Profile, kPlayers> read = profiles;
    int player = -1;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        std::string s = line;
        s.erase(0, s.find_first_not_of(" \t"));
        if (s.empty() || s[0] == '#' || s[0] == ';') continue;
        if (s[0] == '[') {
            player = (s.size() >= 3 && (s[1] == 'P' || s[1] == 'p') && s[2] >= '1' && s[2] <= '4') ? s[2] - '1' : -1;
            continue;
        }
        const size_t eq = s.find('=');
        if (player < 0 || eq == std::string::npos) continue;
        std::string key = s.substr(0, eq);
        key.erase(key.find_last_not_of(" \t") + 1);
        for (char& c : key) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        for (const Key& k : kKeys) {
            uint32_t v = 0;
            if (key == k.name && parse_action(s.substr(eq + 1), v)) read[static_cast<size_t>(player)].*k.field = v;
            else if (key == k.name) std::fprintf(stderr, "ttt2: nx: joycon (G202): ini: P%d %s: unknown action, kept\n", player + 1, k.name);
        }
    }
    std::fclose(f);
    for (uint32_t p = 0; p < kPlayers; ++p) {
        if (valid(read[p])) profiles[p] = read[p];
        else std::fprintf(stderr, "ttt2: nx: joycon (G202): ini: P%u lacks LP, RP, LK, RK or TAG: default profile\n", p + 1);
    }
    return profiles;
}

void save_profiles(const std::array<Profile, kPlayers>& profiles) {
    std::FILE* f = std::fopen(kIniPath, "w");
    if (!f) {
        std::fprintf(stderr, "ttt2: nx: joycon (G202): cannot write %s\n", kIniPath);
        return;
    }
    std::fprintf(f, "# ttt2-nx: Single Joy-Con button profiles, one per player (P1-P4), apart from the whole controller's.\n"
                    "# Used while that player plays with one Joy-Con held sideways. Change them in the game (OPTIONS >\n"
                    "# CONTROLLER SETUP, with the Joy-Con) or here. Buttons by position with the Joy-Con sideways:\n"
                    "# SL, SR, FACE_LEFT, FACE_UP, FACE_DOWN, FACE_RIGHT. The stick is always movement.\n"
                    "# Actions: LP RP LK RK TAG SHIFT OFF, or several joined by + (LP+RP). LP, RP, LK, RK and TAG are needed.\n");
    for (uint32_t p = 0; p < kPlayers; ++p) {
        std::fprintf(f, "\n[P%u]\n", p + 1);
        for (const Key& k : kKeys) std::fprintf(f, "%s=%s\n", k.name, action_text(profiles[p].*k.field).c_str());
    }
    std::fclose(f);
}

// ------------------------------------------------------------------ the block in guest memory

bool identity(const uint8_t* base, uint32_t at) {
    for (uint32_t i = 0; i < kWords; ++i) {
        if (ppc::ld32(base, at + 4 * i) != (1u << i)) return false;
    }
    return true;
}

// The block (table 0) is valid where the three identity tables follow the 12 players' tables.
bool block_valid(uint32_t block) {
    if (block == 0 || !guest_memory_committed(block, 15 * kTable)) return false;
    const uint8_t* base = guest_base();
    const uint32_t ids = block + 12 * kTable;
    return identity(base, ids) && identity(base, ids + kTable) && identity(base, ids + 2 * kTable) &&
           !identity(base, ids - kTable);
}

std::atomic<bool> g_scanning{false};
std::atomic<uint32_t> g_scanned{0};

// As G201b's diagnostic (title/controllers.cpp): MEM2 for three identity tables in a row; the lowest block found
// (a passing copy of the save's text was seen higher up during loading, 0x31005D10).
void scan() {
    const auto start = std::chrono::steady_clock::now();
    const uint8_t* base = guest_base();
    constexpr uint32_t kStart = 0x10000000, kEnd = 0x50000000, kStep = 1u << 20;
    uint32_t found = 0;
    size_t count = 0;
    for (uint32_t chunk = kStart; chunk < kEnd && !found; chunk += kStep) {
        if (!guest_memory_committed(chunk, kStep)) continue;
        const bool next = chunk + kStep < kEnd && guest_memory_committed(chunk + kStep, 3 * kTable);
        const uint32_t end = chunk + kStep - (next ? 0 : 3 * kTable);
        for (uint32_t at = chunk; at < end; at += 4) {
            const uint8_t* p = base + at;
            if (p[3] != 1 || p[0] | p[1] | p[2] || p[7] != 2) continue;
            if (at < kStart + 12 * kTable || !block_valid(at - 12 * kTable)) continue;
            ++count;
            found = at - 12 * kTable;
            break;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "ttt2: nx: joycon (G202): scan in %.0f ms: %s 0x%08X\n", ms, found ? "block at" : "no block", found);
    g_scanned.store(found, std::memory_order_relaxed);
    g_scanning.store(false, std::memory_order_release);
}

// ------------------------------------------------------------------ the players

struct Player {
    bool active = false; // the Joy-Con profile is (or is being put) in the title's tables
    Tables own{};        // the player's tables (the whole controller's): always sane() (G203)
    Tables applied{};    // the profile's tables as written
    Tables previous{};   // the one before (the title may still hold it)
    uint32_t block = 0;  // where `applied` was written (G203: the title's tables can move: 0x12CF4AF0, then 0x12CF50F0)
    bool own_saved = false; // `own` came from SAVE.DAT (the title's tables elsewhere are then not taken as own)
    bool waiting = false;   // "tables not loaded yet" logged
};

void set_applied(Player& pl, const Tables& t) {
    if (t != pl.applied) pl.previous = pl.applied;
    pl.applied = t;
}

std::mutex g_mutex; // the state below (main thread, and the save's reader and writer on guest threads)
bool g_loaded = false, g_enabled = true, g_diag = false;
uint32_t g_force = 0;
std::array<Profile, kPlayers> g_profiles{};
std::array<Player, kPlayers> g_players{};
std::array<bool, kPlayers> g_want{}; // the player's controller is a single Joy-Con (last poll)
uint32_t g_block = 0;
std::chrono::steady_clock::time_point g_last_update{}, g_last_scan{};
bool g_ever_scanned = false;

Tables read_tables(uint32_t block, uint32_t player) {
    Tables t{};
    const uint8_t* base = guest_base();
    for (uint32_t k = 0; k < kTypes; ++k) {
        for (uint32_t w = 0; w < kWords; ++w) t[k][w] = ppc::ld32(base, block + (3 * player + k) * kTable + 4 * w);
    }
    return t;
}

void write_tables(uint32_t block, uint32_t player, const Tables& t) {
    uint8_t* base = guest_base();
    for (uint32_t k = 0; k < kTypes; ++k) {
        for (uint32_t w = 0; w < kWords; ++w) ppc::st32(base, block + (3 * player + k) * kTable + 4 * w, t[k][w]);
    }
}

bool sane(const Tables& t) {
    return sane(t[0]) && sane(t[1]) && sane(t[2]);
}

// Only the words of CONTROLLER SETUP's cells differ (an edit), not the fixed ones (the title loading other tables).
bool only_cells_differ(const Tables& a, const Tables& b) {
    for (uint32_t k = 0; k < kTypes; ++k) {
        for (uint32_t w = 0; w < kWords; ++w) {
            if (a[k][w] != b[k][w] && !editable(static_cast<int>(w))) return false;
        }
    }
    return true;
}

Tables build_all(const Profile& p, const Tables& own) {
    Tables t{};
    for (uint32_t k = 0; k < kTypes; ++k) t[k] = build(p, own[k]);
    return t;
}

// G203 (TTT2_NX_JOYCON_DIAG): a player's TYPE A table, all 32 words, when it is written.
void log_table(const char* what, uint32_t player, const Table& t) {
    char text[32 * 9 + 1];
    size_t n = 0;
    for (uint32_t w = 0; w < kWords; ++w) n += static_cast<size_t>(std::snprintf(text + n, sizeof text - n, " %X", t[w]));
    std::fprintf(stderr, "ttt2: nx: joycon (G203) diag: P%u %s TYPE A:%s\n", player + 1, what, text);
}

void log_profile(const char* what, uint32_t player, const Profile& p) {
    std::fprintf(stderr, "ttt2: nx: joycon (G202): P%u %s: SL %s, SR %s, left %s, up %s, down %s, right %s\n", player + 1, what,
                 action_text(p.sl).c_str(), action_text(p.sr).c_str(), action_text(p.left).c_str(), action_text(p.up).c_str(),
                 action_text(p.down).c_str(), action_text(p.right).c_str());
}

// The block, or 0 (a scan may be started beside the game).
uint32_t locate() {
    if (block_valid(g_block)) return g_block;
    if (g_block) std::fprintf(stderr, "ttt2: nx: joycon (G202): block at 0x%08X gone\n", g_block);
    g_block = 0;
    if (block_valid(kKnownBlock)) {
        g_block = kKnownBlock;
    } else if (const uint32_t s = g_scanned.exchange(0); s && block_valid(s)) {
        g_block = s;
    } else {
        const auto now = std::chrono::steady_clock::now();
        if (!g_scanning.load(std::memory_order_acquire) && (!g_ever_scanned || now - g_last_scan > std::chrono::seconds(15))) {
            g_ever_scanned = true;
            g_last_scan = now;
            g_scanning.store(true);
            std::thread(scan).detach();
        }
        return 0;
    }
    std::fprintf(stderr, "ttt2: nx: joycon (G202): button tables at 0x%08X\n", g_block);
    return g_block;
}

// TTT2_NX_JOYCON_DIAG: the GamePad fighter's raw (+2052) and translated buttons (+2032: 1-4 = 0x200-0x1000).
void fighter_diag() {
    constexpr uint32_t kSidePlayers = 0x1087FB60, kActive = 7808, kPartner = 172, kButtons = 2032, kPad = 2052;
    static uint32_t last_pad = 0, last_buttons = 0, lines = 0;
    const uint8_t* base = guest_base();
    for (uint32_t side = 0; side < 2; ++side) {
        uint32_t f = ppc::ld32(base, kSidePlayers + 4 * side);
        if (!f || !guest_memory_committed(f, 8192)) continue;
        if (!ppc::ld32(base, f + kActive)) f = ppc::ld32(base, f + kPartner);
        if (!f || !guest_memory_committed(f, 8192)) continue;
        const uint32_t pad = ppc::ld32(base, f + kPad), buttons = ppc::ld32(base, f + kButtons);
        if (!pad && !buttons) continue;
        if ((pad != last_pad || buttons != last_buttons) && lines < 400) {
            ++lines;
            std::fprintf(stderr, "ttt2: nx: joycon (G202) diag: side %u pad 0x%08X -> fighter buttons 0x%08X\n", side, pad, buttons);
        }
        last_pad = pad, last_buttons = buttons;
        return;
    }
}

} // namespace

void joycon_profiles_update(const std::array<SlotGrip, 4>& slots) {
    std::lock_guard lock(g_mutex);
    if (!g_loaded) {
        g_loaded = true;
        if (const char* v = std::getenv("TTT2_NX_JOYCON_PROFILES"); v && v[0] == '0') g_enabled = false;
        if (const char* v = std::getenv("TTT2_NX_JOYCON_FORCE")) g_force = static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
        if (const char* v = std::getenv("TTT2_NX_JOYCON_DIAG"); v && v[0] == '1') g_diag = true;
        std::fprintf(stderr, "ttt2: nx: joycon (G202): Single Joy-Con profiles %s%s\n", g_enabled ? "on" : "off (TTT2_NX_JOYCON_PROFILES=0)",
                     g_force ? " (forced players: TTT2_NX_JOYCON_FORCE)" : "");
        if (g_enabled) {
            bool found = false;
            g_profiles = load_profiles(found);
            if (!found) save_profiles(g_profiles);
            for (uint32_t p = 0; p < kPlayers; ++p) log_profile(found ? "profile" : "profile (default, ini written)", p, g_profiles[p]);
        }
    }
    if (!g_enabled) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - g_last_update < std::chrono::milliseconds(100)) return;
    g_last_update = now;
    if (g_diag) fighter_diag();

    bool any = false;
    for (uint32_t p = 0; p < kPlayers; ++p) {
        g_want[p] = slots[p] == SlotGrip::kJoyCon || (g_force >> p & 1);
        any = any || g_want[p] || g_players[p].active;
    }
    if (!any) return;
    // G203: without the title's tables nothing is touched or forgotten (before, every player went inactive and the
    // next find took the profile in memory, or a table not loaded yet, as the player's own).
    const uint32_t block = locate();
    if (!block) return;
    bool profiles_changed = false;
    for (uint32_t p = 0; p < kPlayers; ++p) {
        Player& pl = g_players[p];
        if (!pl.active && !g_want[p]) continue;
        const Tables now = read_tables(block, p);
        if (!pl.active) {
            // G203: only tables the title has loaded are the player's own (G202 console: zeros at 0x12CF4AF0 at
            // 33 ms; kept as own, the profile went out without directions and SAVE.DAT got P1 all OFF).
            if (!sane(now)) {
                if (!pl.waiting) std::fprintf(stderr, "ttt2: nx: joycon (G203): P%u: tables at 0x%08X not loaded yet, waiting\n", p + 1, block);
                pl.waiting = true;
                continue;
            }
            pl.waiting = false;
            pl.own = now;
            pl.own_saved = false;
            set_applied(pl, build_all(g_profiles[p], pl.own));
            write_tables(block, p, pl.applied);
            pl.block = block;
            pl.active = true;
            log_profile("on a single Joy-Con, profile", p, g_profiles[p]);
            if (g_diag) log_table("own", p, pl.own[0]), log_table("profile", p, pl.applied[0]);
            continue;
        }
        if (block != pl.block || now != pl.applied) {
            bool keep = false; // the title's tables stay as they are
            if (now == pl.applied) {
                // The title moved its tables with ours in them.
            } else if (now == pl.own) {
                std::fprintf(stderr, "ttt2: nx: joycon (G202): P%u: the title put its tables back; profile again\n", p + 1);
            } else if (block == pl.block && only_cells_differ(now, pl.applied)) {
                // Changed in CONTROLLER SETUP: the first table that differs is the profile now (the forced cells,
                // ZL, ZR and both sticks, go back to OFF / MOVEMENT).
                uint32_t k = 0;
                while (k + 1 < kTypes && now[k] == pl.applied[k]) ++k;
                const Profile edited = capture(now[k]);
                if (!valid(edited)) {
                    // G203: halfway through an edit (LP, RP, LK, RK or TAG on no button for now): left as it is, or
                    // the screen would jump back under the player's fingers.
                    keep = true;
                } else if (!(edited == g_profiles[p])) {
                    g_profiles[p] = edited;
                    profiles_changed = true;
                    log_profile("changed in CONTROLLER SETUP", p, edited);
                }
            } else if (now == pl.previous) {
                std::fprintf(stderr, "ttt2: nx: joycon (G203): P%u: the title had our tables before; profile again\n", p + 1);
            } else if (sane(now) && pl.own_saved) {
                // G203: own tables from SAVE.DAT are worth more than these (the title's defaults before it copies the
                // save over them, as when it starts).
                std::fprintf(stderr, "ttt2: nx: joycon (G203): P%u: other tables at 0x%08X; profile on the saved own ones\n", p + 1, block);
            } else if (sane(now)) {
                // G203: the title loaded its tables again (or moved them): those are the player's own now.
                std::fprintf(stderr, "ttt2: nx: joycon (G203): P%u: the title's own tables %s; profile on them\n", p + 1,
                             block != pl.block ? "moved here" : "loaded again");
                pl.own = now;
            } else {
                // Not loaded yet where they went: wait, our tables stay remembered.
                if (!pl.waiting) std::fprintf(stderr, "ttt2: nx: joycon (G203): P%u: tables at 0x%08X not loaded yet, waiting\n", p + 1, block);
                pl.waiting = true;
                continue;
            }
            pl.waiting = false;
            set_applied(pl, keep ? now : build_all(g_profiles[p], pl.own));
            if (now != pl.applied) {
                write_tables(block, p, pl.applied);
                if (g_diag) log_table("profile", p, pl.applied[0]);
            }
            pl.block = block;
        }
        if (!g_want[p]) {
            write_tables(block, p, pl.own);
            pl.active = false;
            pl.own_saved = false;
            std::fprintf(stderr, "ttt2: nx: joycon (G202): P%u: whole controller, own buttons back\n", p + 1);
            if (g_diag) log_table("own back", p, pl.own[0]);
        }
    }
    if (profiles_changed) save_profiles(g_profiles);
}

// The save's plain text (a .BIN of SAVE.DAT): the players on a Joy-Con get their own tables in it when it is written
// (`writing`), their profile when it is read back (the title reads SAVE.DAT again as a mode loads and copies the tables
// over its object: G202 Ryujinx, 0x30FFABD0; patched there it never holds the whole controller's meanwhile).
// G203: a broken table (G202 console: P1's three at zero) is mended with its TYPE's preset, read or written; when read,
// the tables in it are the players' own (it is written with them).
void joycon_profiles_save_text(uint8_t* base, uint32_t buf, uint32_t len, bool writing) {
    std::lock_guard lock(g_mutex);
    static uint32_t lines = 0;
    if (!g_enabled || !buf || len < 15 * kTable || !guest_memory_committed(buf, len)) return;
    uint32_t block = 0;
    for (uint32_t at = 12 * kTable; at + 3 * kTable <= len; at += 4) {
        const uint8_t* p = base + buf + at;
        if (p[3] != 1 || p[0] | p[1] | p[2] || p[7] != 2) continue;
        if (!identity(base, buf + at) || !identity(base, buf + at + kTable) || !identity(base, buf + at + 2 * kTable) ||
            identity(base, buf + at - kTable)) {
            continue;
        }
        block = buf + at - 12 * kTable;
        break;
    }
    uint32_t patched = 0, mended = 0;
    if (block) {
        for (uint32_t pl = 0; pl < kPlayers; ++pl) {
            Player& player = g_players[pl];
            Tables text = read_tables(block, pl);
            for (uint32_t k = 0; k < kTypes; ++k) {
                if (sane(text[k])) continue;
                std::fprintf(stderr, "ttt2: nx: joycon (G203): save %s: P%u TYPE %c broken (up 0x%X, Y 0x%X), its preset put in its place\n",
                             writing ? "written" : "read", pl + 1, 'A' + k, text[k][9], text[k][kWordY]);
                text[k] = preset(k);
                ++mended;
            }
            if (writing) {
                if (player.active) text = player.own, ++patched;
            } else if (player.active || g_want[pl]) {
                // Its own tables, as saved: the profile goes on them, in the text and where the title keeps them.
                player.own = text;
                player.own_saved = true;
                set_applied(player, build_all(g_profiles[pl], player.own));
                text = player.applied;
                if (player.active && block_valid(player.block)) write_tables(player.block, pl, player.applied);
                else if (!player.active) player.block = 0, player.active = true; // (taken up where the title keeps them)
                ++patched;
                if (g_diag) log_table("own in the save", pl, player.own[0]), log_table("profile in the save", pl, player.applied[0]);
            }
            write_tables(block, pl, text);
        }
    }
    if ((block || g_diag) && lines < 32) {
        ++lines;
        std::fprintf(stderr, "ttt2: nx: joycon (G202): save %s %u B: button tables %s+%u, %u players' %s, %u tables mended\n",
                     writing ? "written" : "read", len, block ? "at " : "not found ", block ? block - buf : 0, patched,
                     writing ? "own tables in it" : "Joy-Con profile in it", mended);
    }
}

} // namespace cafe::host::nx

// The save's writer (sub_056873B8) encrypts each .BIN of SAVE.DAT's plain text in place through this trampoline (to
// 0x0865927C; the loader decrypts through sub_05687E54, see roster.cpp G199c): r4 = the text, r5 = its length.
PPC_FUNC(sub_05687E34_orig);
PPC_FUNC(sub_05687E34) {
    cafe::host::nx::joycon_profiles_save_text(base, ctx.r[4], ctx.r[5], true);
    sub_05687E34_orig(ctx, base);
}
