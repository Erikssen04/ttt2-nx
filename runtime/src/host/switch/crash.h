#pragma once

// nx: CPU exception reports and the log on the Switch (crash.cpp).

#include <cstddef>
#include <cstdint>

namespace cafe::host::nx {

// Notes the ELF's base for the reports and catches std::terminate.
void install_crash_handler();
// Flushes stdout and stderr and commits the SD card (the log survives a crash after it).
void flush_and_commit_log();
// An address in our code as an offset in ttt2-nx.elf (for addr2line); other addresses unchanged.
uintptr_t elf_offset(uintptr_t address);
// S3-V: one line with the heap (malloc's arena, in use, free in it, not yet claimed), for the 10 s heartbeat.
void log_heap();
// S3-V: logs a failed malloc in operator new (size, thread, heap, backtrace); the first four only.
void report_failed_new(std::size_t size);

} // namespace cafe::host::nx
