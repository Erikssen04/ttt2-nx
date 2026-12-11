#pragma once

// G202 (Joy-Con fase 2): Single Joy-Con button profiles, one per player, apart from the whole controller's.

#include <array>
#include <cstdint>

namespace cafe::host::nx {

// What drives each of the title's controllers (0 the GamePad = P1, 1-3 Pro Controllers 1-3 = P2-P4).
enum class SlotGrip { kNone = -1, kWhole = 0, kJoyCon = 1 };

// Every input poll (main thread): while a player's controller is a single Joy-Con, that player's three button tables
// (TYPE A/B/C) in the title's save object hold their Single Joy-Con profile (sdmc:/switch/ttt2-nx/joycon_profiles.ini);
// otherwise their own. SAVE.DAT keeps the whole controller's tables (the save's encryption is hooked).
void joycon_profiles_update(const std::array<SlotGrip, 4>& slots);

// SAVE.DAT's plain text as it is encrypted (`writing`) or right after it is decrypted (title/roster.cpp, G202b):
// the players on a Joy-Con get their own tables in it, or their profile.
void joycon_profiles_save_text(uint8_t* base, uint32_t buf, uint32_t len, bool writing);

} // namespace cafe::host::nx
