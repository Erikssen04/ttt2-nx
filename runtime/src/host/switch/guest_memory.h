#pragma once

// nx: guest memory on Horizon. memory.cpp's reservation and commits call these on the Switch.
//
// The 4 GiB window is reserved in the code region (virtmemFindCodeMemory) at a 2 MiB boundary; each
// committed run is backed by heap memory mapped there with svcMapProcessCodeMemory and made read-write
// with svcSetProcessMemoryPermission, as SwitchWakerHD does. Needs hbmenu in title-override mode (the
// syscalls are hinted only there, and an applet has far less memory).

#include <cstdint>

namespace cafe::host::nx {

// Reserves `size` bytes of address space; fatal on failure.
void* reserve_guest_space(uint64_t size);
// Backs [at, at + size) with zeroed memory, readable and writable; page-aligned; fatal on failure.
void commit_guest_range(uint8_t* at, uint64_t size);
// Bytes committed so far.
uint64_t committed_guest_bytes();

// F2.3, decision D2 (plan A): when the GPU reads guest memory in place (the deko3d renderer sets this), what
// the CPU wrote must leave its data cache before the GPU reads it: the title's DCFlushRange/DCInvalidateRange
// and GX2Invalidate(CPU) call flush_guest_dcache, which then cleans and invalidates the range
// (armDCacheFlush, by address: every core's cache; ~36 us per MiB on the console). Otherwise it does nothing,
// as on a PC.
void set_gpu_reads_guest(bool on);
void flush_guest_dcache(uint32_t address, uint32_t size);

} // namespace cafe::host::nx
