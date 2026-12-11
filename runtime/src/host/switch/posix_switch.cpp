// nx: POSIX calls newlib declares and libnx does not implement (found at link time, F1.1).

#include <mutex>
#include <pthread.h>
#include <sys/types.h>
#include <unistd.h>

namespace {
// lseek + read/write move the descriptor's position: one at a time, as file_io.h's Windows branch does.
std::mutex g_position_mutex;
} // namespace

extern "C" {

ssize_t pread(int fd, void* buffer, size_t size, off_t at) {
    std::lock_guard lock(g_position_mutex);
    if (lseek(fd, at, SEEK_SET) < 0) return -1;
    return read(fd, buffer, size);
}

ssize_t pwrite(int fd, const void* buffer, size_t size, off_t at) {
    std::lock_guard lock(g_position_mutex);
    if (lseek(fd, at, SEEK_SET) < 0) return -1;
    return write(fd, buffer, size);
}

// Horizon threads have no name a user process can set; the profiler and heartbeat keep their own.
int pthread_setname_np(pthread_t, const char*) { return 0; }

// libsysbase's pthread_detach calls this weak symbol, which libnx leaves undefined: std::thread::detach()
// then failed (found in Ryujinx, 2026-11-15: the start hung at title::prepare_controllers' detached drawing
// thread; SwitchWakerHD's switch-port.md reports the same, "Function not implemented"). A detached thread's
// libnx resources are not freed when it ends; the runtime's detached threads live as long as the process.
int __syscall_thread_detach(void*) { return 0; }

} // extern "C"
