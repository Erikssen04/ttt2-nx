// nx: CPU exceptions on the Switch (libnx calls __libnx_exception_handler on its own stack). Reports what
// diagnostics.cpp's fault handler reports on a PC: the guest address of a fault inside guest memory, the
// host code offset (aarch64-none-elf-addr2line -f -e ttt2-nx.elf <offset> names the guest function) and
// the guest registers and backtrace. The ELF's base comes from svcQueryMemory on our own code: in a PIE,
// &__start__ is 0.

#include "host/switch/crash.h"

#include "cafe/ppc_context.h"
#include "cafe/runtime.h"

#include <switch.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <exception>
#include <malloc.h>
#include <new>
#include <typeinfo>
#include <unistd.h>
#include <unwind.h>

extern "C" char* fake_heap_end; // libnx: the end of the newlib heap

extern "C" {
alignas(16) unsigned char __nx_exception_stack[0x10000];
u64 __nx_exception_stack_size = sizeof(__nx_exception_stack);
}

namespace cafe::host::nx {
namespace {

uintptr_t g_text_start = 0, g_text_end = 0;
std::atomic<int> g_in_crash{0};

uintptr_t offset(uintptr_t address) {
    return address >= g_text_start && address < g_text_end ? address - g_text_start : address;
}

void flush_log() {
    std::fflush(stdout);
    std::fflush(stderr);
    fsdevCommitDevice("sdmc");
}

// S3-V (nx, 2026-11-29): what a crash report needs, written without allocating (fprintf on stderr's static
// buffer): the heap, the calling thread and its backtrace as ELF offsets. Only called when something fails.
void report_heap(const char* tag) {
    const struct mallinfo mi = mallinfo();
    const long long unclaimed = static_cast<long long>(fake_heap_end - static_cast<char*>(sbrk(0)));
    std::fprintf(stderr,
                 "ttt2: nx: heap%s: arena %lld KiB, in use %lld KiB, free in arena %lld KiB, unclaimed %lld KiB\n", tag,
                 static_cast<long long>(mi.arena) / 1024, static_cast<long long>(mi.uordblks) / 1024,
                 static_cast<long long>(mi.fordblks) / 1024, unclaimed / 1024);
    // S3-X (G121): what a failed thread creation can run out of with the heap still free: the process's memory
    // outside the heap, its system resource (kernel objects) and the kernel's resource limits.
    u64 total = 0, used = 0, sys_total = 0, sys_used = 0;
    svcGetInfo(&total, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0);
    svcGetInfo(&used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0);
    svcGetInfo(&sys_total, InfoType_SystemResourceSizeTotal, CUR_PROCESS_HANDLE, 0);
    svcGetInfo(&sys_used, InfoType_SystemResourceSizeUsed, CUR_PROCESS_HANDLE, 0);
    // (No svcGetThreadList: Ryujinx 1.3.3 does not implement SVC 0x66 and dies; the thread limit's current value
    // below is the process's live threads.)
    s64 lim_cur[5] = {-1, -1, -1, -1, -1}, lim_max[5] = {-1, -1, -1, -1, -1};
    u64 limit = 0;
    if (R_SUCCEEDED(svcGetInfo(&limit, InfoType_ResourceLimit, INVALID_HANDLE, 0)) && limit != 0) {
        for (int r = 0; r < 5; ++r) {
            svcGetResourceLimitCurrentValue(&lim_cur[r], static_cast<Handle>(limit), static_cast<LimitableResource>(r));
            svcGetResourceLimitLimitValue(&lim_max[r], static_cast<Handle>(limit), static_cast<LimitableResource>(r));
        }
        svcCloseHandle(static_cast<Handle>(limit));
    }
    std::fprintf(stderr,
                 "ttt2: nx: process%s: memory %llu/%llu KiB (free %lld KiB), system resource %llu/%llu KiB; "
                 "limits: memory %lld/%lld MiB, threads %lld/%lld, events %lld/%lld, transfer mem %lld/%lld, sessions %lld/%lld\n",
                 tag, static_cast<unsigned long long>(used / 1024), static_cast<unsigned long long>(total / 1024),
                 static_cast<long long>(total - used) / 1024, static_cast<unsigned long long>(sys_used / 1024),
                 static_cast<unsigned long long>(sys_total / 1024),
                 static_cast<long long>(lim_cur[0] >> 20), static_cast<long long>(lim_max[0] >> 20),
                 static_cast<long long>(lim_cur[1]), static_cast<long long>(lim_max[1]), static_cast<long long>(lim_cur[2]),
                 static_cast<long long>(lim_max[2]), static_cast<long long>(lim_cur[3]), static_cast<long long>(lim_max[3]),
                 static_cast<long long>(lim_cur[4]), static_cast<long long>(lim_max[4]));
}

void report_thread() {
    u64 tid = 0;
    svcGetThreadId(&tid, CUR_THREAD_HANDLE);
    std::fprintf(stderr, "ttt2: nx: thread id %llu on core %d (%s)\n", static_cast<unsigned long long>(tid),
                 static_cast<int>(svcGetCurrentProcessorNumber()),
                 current_context() != nullptr ? "guest thread" : "host thread");
}

_Unwind_Reason_Code backtrace_step(_Unwind_Context* uc, void* arg) {
    int& n = *static_cast<int*>(arg);
    const uintptr_t pc = _Unwind_GetIP(uc);
    if (pc == 0) return _URC_END_OF_STACK;
    std::fprintf(stderr, "ttt2: nx:   #%02d ttt2-nx.elf+0x%llX\n", n, static_cast<unsigned long long>(offset(pc)));
    return ++n >= 48 ? _URC_END_OF_STACK : _URC_NO_REASON;
}

void report_backtrace() {
    std::fprintf(stderr, "ttt2: nx: backtrace (aarch64-none-elf-addr2line -f -C -i -e ttt2-nx.elf <offset>):\n");
    int n = 0;
    _Unwind_Backtrace(backtrace_step, &n);
}

void on_terminate() {
    if (g_in_crash.exchange(1) != 0) svcExitProcess();
    std::fprintf(stderr, "\nttt2: nx: std::terminate (uncaught exception)\n");
    if (const std::type_info* type = abi::__cxa_current_exception_type()) {
        const char* text = "";
        try {
            std::rethrow_exception(std::current_exception());
        } catch (const std::exception& e) {
            text = e.what();
        } catch (...) {
        }
        std::fprintf(stderr, "ttt2: nx: exception type %s, what() \"%s\"\n", type->name(), text);
    } else {
        std::fprintf(stderr, "ttt2: nx: no active exception (std::terminate called directly)\n");
    }
    report_thread();
    report_heap(" at terminate");
    report_backtrace();
    if (PPCContext* ctx = current_context()) print_guest_state(*ctx);
    flush_log();
    svcExitProcess();
}

} // namespace

void install_crash_handler() {
    MemoryInfo info{};
    u32 page = 0;
    if (R_SUCCEEDED(svcQueryMemory(&info, &page, reinterpret_cast<u64>(&install_crash_handler)))) {
        g_text_start = info.addr;
        g_text_end = info.addr + info.size;
    }
    std::set_terminate(on_terminate);
    std::fprintf(stderr, "ttt2: nx: ELF text=0x%llX-0x%llX\n", static_cast<unsigned long long>(g_text_start),
                 static_cast<unsigned long long>(g_text_end));
}

void flush_and_commit_log() { flush_log(); }

void log_heap() { report_heap(""); }

// S3-V: the first few failed mallocs of operator new (see below).
void report_failed_new(std::size_t size) {
    static std::atomic<int> s_reported{0};
    if (s_reported.fetch_add(1, std::memory_order_relaxed) >= 4) return;
    std::fprintf(stderr, "\nttt2: nx: operator new: malloc of %zu bytes failed\n", size);
    report_thread();
    report_heap(" at the failed malloc");
    report_backtrace();
    flush_log();
}

uintptr_t elf_offset(uintptr_t address) { return offset(address); }

} // namespace cafe::host::nx

extern "C" void __libnx_exception_handler(ThreadExceptionDump* ctx) {
    using namespace cafe::host::nx;
    if (g_in_crash.exchange(1) != 0) svcExitProcess();
    const uintptr_t far = ctx->far.x;
    const auto base = reinterpret_cast<uintptr_t>(cafe::guest_base());
    std::fprintf(stderr, "\nttt2: nx: CPU exception (desc 0x%X, ESR 0x%08X)\n", ctx->error_desc, ctx->esr);
    if (base != 0 && far >= base && far - base < (uint64_t{1} << 32) + 0x10000) {
        std::fprintf(stderr, "guest memory fault: access to unmapped guest address 0x%08llX\n",
                     static_cast<unsigned long long>(far - base));
    } else {
        std::fprintf(stderr, "host fault address 0x%llX\n", static_cast<unsigned long long>(far));
    }
    std::fprintf(stderr, "host code: ttt2-nx.elf+0x%llX (lr +0x%llX), ELF text=0x%llX\n",
                 static_cast<unsigned long long>(offset(ctx->pc.x)), static_cast<unsigned long long>(offset(ctx->lr.x)),
                 static_cast<unsigned long long>(g_text_start));
    if (cafe::PPCContext* guest = cafe::current_context()) cafe::print_guest_state(*guest);
    flush_log();
    svcExitProcess();
}

// S3-V: operator new as libstdc++'s (malloc, then the new_handler loop, then std::bad_alloc), but when malloc
// fails it first logs the size asked for, the heap, the thread and the backtrace, so a later std::terminate says
// what ran out. The normal path is the same as before: one malloc and a null test. operator delete stays
// libstdc++'s, which calls free().
void* operator new(std::size_t size) {
    if (size == 0) size = 1;
    for (;;) {
        if (void* p = std::malloc(size)) return p;
        cafe::host::nx::report_failed_new(size);
        std::new_handler handler = std::get_new_handler();
        if (handler == nullptr) throw std::bad_alloc();
        handler();
    }
}
