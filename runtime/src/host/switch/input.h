#pragma once

// nx F3: the Switch's controllers (libnx `pad`) as the title's: see ARQUITECTURA_NX §3.6.

#include <functional>

namespace cafe::host::nx {

// Opens the npads (handheld + Npad 1 as one player, Npad 2-4 beside it). Call once, before the title runs.
void input_init();
// Reads the pads and gives the title their states (set_gamepad_state / set_pro_controller_states).
// Called from the process's main thread every few ms.
void input_poll();
// The title's "several players" check (as host::on_own_controllers).
void input_set_own_check(std::function<bool(bool joined)> check);
// Stops any active controller vibration (call before exit).
void input_stop_rumble();
// Requests the Switch Controller Support applet (1-4P pair / split Joy-Cons) on the next input poll.
void input_request_controller_applet();

} // namespace cafe::host::nx
