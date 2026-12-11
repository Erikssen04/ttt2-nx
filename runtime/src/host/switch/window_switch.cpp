// nx: host/window.h on the Switch, phase F1: no window and no controllers yet (the GPU backend is the
// null one, and input comes from TTT2_INPUT_SCRIPT). Behaves as window.cpp does on a PC run without a
// window: controller kind "nintendo" since G147 a (or TTT2_CONTROLLER), the keyboard as the GamePad's device (or
// TTT2_DEVICES). HID input is phase F3.

#include "host/window.h"

#include "cafe/runtime.h"
#include "gpu/backend.h"
#include "host/switch/input.h"

#include <cstdlib>
#include <mutex>
#include <string>

namespace cafe::host {
namespace {

// G147 a: a Nintendo controller (the Switch's own buttons are where the Wii U's are): title/presentation.cpp then
// keeps the title's "A confirms" (b13-4 on hardware: menus confirm with A, the legend says A). Before: kOther, the PC
// stub's default, which made B confirm. TTT2_CONTROLLER=other brings that back.
Controller g_controller = Controller::kNintendo;
std::array<std::optional<Device>, kControllers> g_devices{Device::kKeyboard};
std::mutex g_devices_mutex;

} // namespace

bool open_window(const char*) { return false; }
bool window_open() { return false; }
void set_window_icon(const std::vector<uint8_t>&, uint32_t, uint32_t) {}

Controller active_controller() { return g_controller; }

void on_controller_change(std::function<void(Controller)> callback) {
    if (const char* forced = std::getenv("TTT2_CONTROLLER")) {
        const std::string kind = forced;
        g_controller = kind == "playstation" ? Controller::kPlayStation
                       : kind == "nintendo"  ? Controller::kNintendo
                                             : Controller::kOther;
    }
    if (callback) callback(g_controller);
}

void on_own_controllers(std::function<bool(bool)> check) { nx::input_set_own_check(std::move(check)); }

std::array<std::optional<Device>, kControllers> controller_devices() {
    std::lock_guard lock(g_devices_mutex);
    return g_devices;
}

void on_controller_devices_change(std::function<void()> callback) {
    if (const char* fixed = std::getenv("TTT2_DEVICES")) {
        std::array<std::optional<Device>, kControllers> devices{};
        const std::string list = fixed;
        size_t c = 0;
        for (size_t pos = 0; pos <= list.size() && c < kControllers; ++c) {
            const size_t end = std::min(list.find(',', pos), list.size());
            const std::string name = list.substr(pos, end - pos);
            devices[c] = name == "playstation" ? Device::kPlayStation
                         : name == "nintendo"  ? Device::kNintendo
                         : name == "xbox"      ? Device::kXbox
                         : name == "keyboard"  ? std::optional<Device>(Device::kKeyboard)
                                               : std::nullopt;
            pos = end + 1;
        }
        std::lock_guard lock(g_devices_mutex);
        g_devices = devices;
    }
    if (callback) callback();
}

bool run_event_loop(const std::function<bool()>&) { return true; }

// The renderer's side: no Vulkan on the Switch.
std::vector<const char*> vulkan_instance_extensions() { return {}; }
VkSurfaceKHR create_vulkan_surface(VkInstance) { fatal("nx: there is no Vulkan surface on the Switch"); }
void drawable_size(uint32_t& width, uint32_t& height) { width = 1280, height = 720; }
void display_size(uint32_t& width, uint32_t& height) { width = 1280, height = 720; }
float display_refresh_rate() { return 60.0f; }
float window_refresh_rate() { return 60.0f; }

} // namespace cafe::host

namespace cafe::gpu {
// command_processor.cpp asks for it only while a window is open, which never happens here.
std::unique_ptr<Backend> make_vulkan_backend() { fatal("nx: no Vulkan renderer on the Switch"); }
} // namespace cafe::gpu

// nx (build 5, G134): libnx's default window (default_window.o: the same calls, 1280x720, scaling FitToLayer),
// defined here so that its display stays reachable: vi gives a display's vsync event to whoever opened it, and a
// second viOpenDefaultDisplay fails as already open (0x1272 in Ryujinx). These strong definitions keep the
// linker from pulling libnx's object (nothing else references it).
#include <switch.h>

namespace {
ViDisplay g_nx_vi_display;
ViLayer g_nx_vi_layer;
NWindow g_nx_default_window;
bool g_nx_display_open = false;
} // namespace

extern "C" {

NWindow* nwindowGetDefault(void) { return &g_nx_default_window; }

ViDisplay* ttt2_nx_default_display(void) { return g_nx_display_open ? &g_nx_vi_display : nullptr; }

void __nx_win_init(void) {
    Result rc = viInitialize(ViServiceType_Default);
    if (R_SUCCEEDED(rc)) {
        rc = viOpenDefaultDisplay(&g_nx_vi_display);
        if (R_SUCCEEDED(rc)) {
            rc = viCreateLayer(&g_nx_vi_display, &g_nx_vi_layer);
            if (R_SUCCEEDED(rc)) {
                rc = viSetLayerScalingMode(&g_nx_vi_layer, ViScalingMode_FitToLayer);
                if (R_SUCCEEDED(rc)) {
                    rc = nwindowCreateFromLayer(&g_nx_default_window, &g_nx_vi_layer);
                    if (R_SUCCEEDED(rc)) nwindowSetDimensions(&g_nx_default_window, 1280, 720);
                }
                if (R_FAILED(rc)) viCloseLayer(&g_nx_vi_layer);
            }
            if (R_FAILED(rc)) viCloseDisplay(&g_nx_vi_display);
        }
        if (R_FAILED(rc)) viExit();
    }
    if (R_FAILED(rc)) diagAbortWithResult(MAKERESULT(Module_Libnx, LibnxError_BadGfxInit));
    g_nx_display_open = true;
}

void __nx_win_exit(void) {
    g_nx_display_open = false;
    nwindowClose(&g_nx_default_window);
    viCloseLayer(&g_nx_vi_layer);
    viCloseDisplay(&g_nx_vi_display);
    viExit();
}

} // extern "C"
