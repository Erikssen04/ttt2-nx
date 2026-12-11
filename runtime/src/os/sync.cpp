// OSMutex, OSCond, OSSemaphore, OSEvent, OSMessageQueue, OSThreadQueue and
// the interrupt lock. Observable state lives in the game's structures
// (layouts as in Cemu's coreinit headers); host maps hold wake-up
// generations for objects whose state is only "who is sleeping".

#include "kernel.h"

#include "cafe/export.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace cafe::os {
namespace {

// ------------------------------------------------------------ interrupts
// Disabling interrupts on a Cafe core stops preemption there; games use it
// as a lock against other threads on that core and against alarm callbacks.
// With every guest thread truly parallel it has to exclude all of them.
Thread* g_interrupt_owner = nullptr;

constexpr uint32_t kMutexMagic = 0x6D557458;     // 'mUtX'
constexpr uint32_t kCondMagic = 0x634E6456;      // 'cNdV'
constexpr uint32_t kSemaphoreMagic = 0x73506852; // 'sPhR'
constexpr uint32_t kEventMagic = 0x65566E54;     // 'eVnT'
constexpr uint32_t kQueueMagic = 0x6D536751;     // 'mSgQ'

// Wake-up generation per object address (conditions, thread queues).
std::unordered_map<uint32_t, uint64_t> g_generations;

// OSMutex: +0x1C owner, +0x20 lock count. OSThreadQueue at +0x0C.
//
// The owner word is taken and released atomically, so an uncontended lock or
// unlock never takes the kernel mutex (nx F1.8d, 2026-11-15: on the Switch the
// title's main thread spent 10 % of its time in OSLockMutex/OSUnlockMutex,
// nearly all of it blocked on the kernel mutex, not on the title's mutexes).
// Only the owner touches the count, and it is 0 whenever the owner word is.
// A thread that has to wait counts itself in g_mutex_waiters (under the kernel
// mutex) before it first tries the owner word; an unlock stores 0 to the owner
// word and then reads g_mutex_waiters, both sequentially consistent, so either
// the waiter's attempt sees 0 or the unlock sees the waiter and wakes it under
// the kernel mutex, which the waiter holds until it sleeps.
std::atomic<uint32_t> g_mutex_waiters{0};

uint32_t* owner_word(uint32_t m) { return reinterpret_cast<uint32_t*>(guest_base() + m + 0x1C); }
uint32_t mutex_owner(uint32_t m) { return __builtin_bswap32(__atomic_load_n(owner_word(m), __ATOMIC_SEQ_CST)); }
bool try_take_mutex(uint32_t m, uint32_t self) {
    uint32_t expected = 0;
    return __atomic_compare_exchange_n(owner_word(m), &expected, __builtin_bswap32(self), false, __ATOMIC_SEQ_CST,
                                       __ATOMIC_SEQ_CST);
}
void release_owner(uint32_t m) { __atomic_store_n(owner_word(m), 0u, __ATOMIC_SEQ_CST); }

// Takes the owner word, waiting if another thread holds it (kernel mutex held).
void wait_and_take_mutex(KernelLock& lock, uint32_t mutex, uint32_t self) {
    g_mutex_waiters.fetch_add(1, std::memory_order_seq_cst);
    wait_until(lock, mutex, [&] { return try_take_mutex(mutex, self); });
    g_mutex_waiters.fetch_sub(1, std::memory_order_seq_cst);
}

void lock_mutex(uint32_t mutex, uint32_t self) {
    if (mutex_owner(mutex) != self && !try_take_mutex(mutex, self)) {
        KernelLock lock(kernel_mutex());
        wait_and_take_mutex(lock, mutex, self);
    }
    field<int32_t>(mutex, 0x20) += 1;
}

void unlock_mutex(uint32_t mutex, uint32_t self) {
    if (mutex_owner(mutex) != self) {
        fatal("OSUnlockMutex on 0x%08X by a thread that does not own it", mutex);
    }
    be<int32_t>& count = field<int32_t>(mutex, 0x20);
    count -= 1;
    if (count == 0) {
        release_owner(mutex);
        if (g_mutex_waiters.load(std::memory_order_seq_cst) != 0) {
            {
                KernelLock lock(kernel_mutex());
            }
            wake(mutex);
        }
    }
}

} // namespace

void acquire_interrupt_lock(KernelLock& lock, Thread* self) {
    wait_channel(kWaitInterrupts).wait(lock, [&] { return g_interrupt_owner == nullptr || g_interrupt_owner == self; });
    g_interrupt_owner = self;
    self->interrupts_disabled = true;
}

void release_interrupt_lock_for_wait(Thread* self, bool& was_held) {
    was_held = self != nullptr && g_interrupt_owner == self;
    if (was_held) {
        g_interrupt_owner = nullptr;
        self->interrupts_disabled = false;
        wake(kWaitInterrupts);
    }
}

void reacquire_interrupt_lock_after_wait(KernelLock& lock, Thread* self, bool was_held) {
    if (was_held) {
        acquire_interrupt_lock(lock, self);
    }
}

namespace {

uint32_t OSDisableInterrupts() {
    KernelLock lock(kernel_mutex());
    Thread* self = current_thread();
    if (self->interrupts_disabled) return 0;
    acquire_interrupt_lock(lock, self);
    return 1;
}

uint32_t OSRestoreInterrupts(uint32_t enable) {
    KernelLock lock(kernel_mutex());
    Thread* self = current_thread();
    const uint32_t previous = self->interrupts_disabled ? 0 : 1;
    if (enable && self->interrupts_disabled) {
        bool held = false;
        release_interrupt_lock_for_wait(self, held);
    } else if (!enable && !self->interrupts_disabled) {
        acquire_interrupt_lock(lock, self);
    }
    return previous;
}

// ------------------------------------------------------------------ mutex
void OSInitMutex(GuestAddress mutex) {
    std::memset(mutex.as<uint8_t>(), 0, 0x2C);
    field<uint32_t>(mutex.value, 0) = kMutexMagic;
}

void OSLockMutex(GuestAddress mutex) {
    lock_mutex(mutex.value, current_thread()->guest);
}

bool OSTryLockMutex(GuestAddress mutex) {
    const uint32_t self = current_thread()->guest;
    if (mutex_owner(mutex.value) != self && !try_take_mutex(mutex.value, self)) return false;
    field<int32_t>(mutex.value, 0x20) += 1;
    return true;
}

void OSUnlockMutex(GuestAddress mutex) {
    unlock_mutex(mutex.value, current_thread()->guest);
}

// -------------------------------------------------------------- condition
void OSInitCond(GuestAddress cond) {
    std::memset(cond.as<uint8_t>(), 0, 0x1C);
    field<uint32_t>(cond.value, 0) = kCondMagic;
}

// S3-N (nx, 2026-11-28): atomic waiter count per condition hash (same protocol as g_semaphore_waiters).
// In Riverside Promenade OSSignalCond spent 3.88 % of the main thread on kernel_mutex()/svcArbitrateLock;
// when nobody is waiting on the condition, OSSignalCond returns without taking kernel_mutex(), and when
// waking waiters, kernel_mutex() is released before wake() to avoid Horizon mutex hand-off stalls.
std::atomic<uint32_t> g_cond_waiters[256];
std::atomic<uint32_t>& cond_waiters(uint32_t c) { return g_cond_waiters[(c * 0x9E3779B1u) >> 24]; }

// Releases the mutex completely, waits for a signal, then restores the
// mutex with its previous recursion count.
void OSWaitCond(GuestAddress cond, GuestAddress mutex) {
    KernelLock lock(kernel_mutex());
    const uint32_t self = current_thread()->guest;
    if (mutex_owner(mutex.value) != self) {
        fatal("OSWaitCond with mutex 0x%08X not held by the caller", mutex.value);
    }
    const int32_t depth = field<int32_t>(mutex.value, 0x20);
    field<int32_t>(mutex.value, 0x20) = 0;
    // S3-T (nx, 2026-11-29): count this waiter BEFORE releasing the guest mutex. OSSignalCond skips the kernel
    // mutex when the count is 0 (S3-N); counting after release_owner() let another thread take the mutex on its
    // lock-free path, signal, see 0 and return before this thread slept (lost wake-up). Now any thread that
    // takes the mutex after release_owner() sees the count (both seq_cst), takes the kernel mutex, which this
    // thread holds until it sleeps, and its generation bump wakes it.
    std::atomic<uint32_t>& cw = cond_waiters(cond.value);
    cw.fetch_add(1, std::memory_order_seq_cst);
    release_owner(mutex.value);
    if (g_mutex_waiters.load(std::memory_order_seq_cst) != 0) {
        wake(mutex.value); // under the kernel mutex: reaches every waiter
    }
    const uint64_t generation = g_generations[cond.value];
    wait_until(lock, cond.value, [&] { return g_generations[cond.value] != generation; });
    cw.fetch_sub(1, std::memory_order_seq_cst);
    wait_and_take_mutex(lock, mutex.value, self);
    field<int32_t>(mutex.value, 0x20) = depth;
}

// Wakes every thread waiting on the condition.
void OSSignalCond(GuestAddress cond) {
    if (cond_waiters(cond.value).load(std::memory_order_seq_cst) == 0) return;
    {
        KernelLock lock(kernel_mutex());
        ++g_generations[cond.value];
    }
    wake(cond.value);
}

// -------------------------------------------------------------- semaphore
// OSSemaphore: +0x0C count.
//
// The count is changed atomically, so a wait that finds it positive and a
// signal nobody waits for never take the kernel mutex (nx S2-E, 2026-11-23: in
// Fireworks over Barcelona the title's main thread spent ~1.5 % blocked on the
// kernel mutex in OSWaitSemaphore/OSSignalSemaphore). Same protocol as the
// mutex owner word: a thread that has to sleep counts itself in the waiter
// slot of the semaphore's hash (under the kernel mutex) before it first tries
// the count; a signal adds to the count and then reads that slot, both
// sequentially consistent, so either the waiter's attempt sees the new count
// or the signal sees the waiter and wakes it under the kernel mutex, which the
// waiter holds until it sleeps. Two semaphores sharing a slot only cost an
// unneeded wake-up.
std::atomic<uint32_t> g_semaphore_waiters[256];

// G144 c (R3 of ANALISIS-RECOMPS-NX.md): TTT2_NX_SEM_STATS=1 measures the semaphore hand-offs that sleep: how
// many, and the time from the OSSignalSemaphore that wakes a waiter to that waiter running again (Customize, G137:
// two threads take turns, each turn pays this). Every ~10 s, a line; nothing when off.
const bool g_sem_stats = [] {
    const char* v = std::getenv("TTT2_NX_SEM_STATS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}();
std::atomic<int64_t> g_sem_signal_ns[256];
std::atomic<uint32_t> g_sem_slot_addr[256];
std::atomic<uint32_t> g_sem_slot_count[256];
std::atomic<uint64_t> g_sem_slept{0}, g_sem_measured{0}, g_sem_lat_ns{0}, g_sem_max_ns{0}, g_sem_hist[5];
std::atomic<int64_t> g_sem_next_report{0};

int64_t sem_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void sem_report(int64_t now) {
    int64_t due = g_sem_next_report.load(std::memory_order_relaxed);
    if (due == 0) {
        g_sem_next_report.compare_exchange_strong(due, now + 10'000'000'000ll);
        return;
    }
    if (now < due || !g_sem_next_report.compare_exchange_strong(due, now + 10'000'000'000ll)) return;
    const uint64_t slept = g_sem_slept.exchange(0), n = g_sem_measured.exchange(0), lat = g_sem_lat_ns.exchange(0);
    const uint64_t mx = g_sem_max_ns.exchange(0);
    uint64_t h[5];
    for (int i = 0; i < 5; ++i) h[i] = g_sem_hist[i].exchange(0);
    uint32_t top[3] = {0, 0, 0}, top_n[3] = {0, 0, 0};
    for (int i = 0; i < 256; ++i) {
        const uint32_t c = g_sem_slot_count[i].exchange(0);
        for (int k = 0; k < 3; ++k) {
            if (c > top_n[k]) {
                for (int j = 2; j > k; --j) top[j] = top[j - 1], top_n[j] = top_n[j - 1];
                top[k] = g_sem_slot_addr[i].load(std::memory_order_relaxed), top_n[k] = c;
                break;
            }
        }
    }
    std::fprintf(stderr, "ttt2: os: semaphore hand-offs (G144 c): %llu waits slept in ~10 s, %llu measured: wake latency mean %.1f us, "
                         "max %.1f us; <20 us %llu, <50 %llu, <200 %llu, <1 ms %llu, >=1 ms %llu; top 0x%08X %u, 0x%08X %u, 0x%08X %u\n",
                 static_cast<unsigned long long>(slept), static_cast<unsigned long long>(n), n ? lat / 1e3 / n : 0.0, mx / 1e3,
                 static_cast<unsigned long long>(h[0]), static_cast<unsigned long long>(h[1]), static_cast<unsigned long long>(h[2]),
                 static_cast<unsigned long long>(h[3]), static_cast<unsigned long long>(h[4]), top[0], top_n[0], top[1], top_n[1],
                 top[2], top_n[2]);
}

std::atomic<uint32_t>& semaphore_waiters(uint32_t s) { return g_semaphore_waiters[(s * 0x9E3779B1u) >> 24]; }
uint32_t* semaphore_count(uint32_t s) { return reinterpret_cast<uint32_t*>(guest_base() + s + 0x0C); }

// Takes one unit if the count is positive; `previous` gets the count it saw.
bool try_take_semaphore(uint32_t s, int32_t& previous) {
    uint32_t* word = semaphore_count(s);
    uint32_t raw = __atomic_load_n(word, __ATOMIC_SEQ_CST);
    for (;;) {
        previous = static_cast<int32_t>(__builtin_bswap32(raw));
        if (previous <= 0) return false;
        const uint32_t next = __builtin_bswap32(static_cast<uint32_t>(previous - 1));
        if (__atomic_compare_exchange_n(word, &raw, next, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return true;
    }
}

void OSInitSemaphore(GuestAddress semaphore, int32_t count) {
    std::memset(semaphore.as<uint8_t>(), 0, 0x20);
    field<uint32_t>(semaphore.value, 0) = kSemaphoreMagic;
    field<int32_t>(semaphore.value, 0x0C) = count;
}

int32_t OSWaitSemaphore(GuestAddress semaphore) {
    const uint32_t s = semaphore.value;
    int32_t previous = 0;
    if (try_take_semaphore(s, previous)) return previous;
    KernelLock lock(kernel_mutex());
    std::atomic<uint32_t>& waiters = semaphore_waiters(s);
    waiters.fetch_add(1, std::memory_order_seq_cst);
    const int64_t t0 = g_sem_stats ? sem_now_ns() : 0;
    wait_until(lock, s, [&] { return try_take_semaphore(s, previous); });
    waiters.fetch_sub(1, std::memory_order_seq_cst);
    if (g_sem_stats) { // G144 c
        const int64_t now = sem_now_ns();
        const uint32_t slot = (s * 0x9E3779B1u) >> 24;
        g_sem_slept.fetch_add(1, std::memory_order_relaxed);
        g_sem_slot_addr[slot].store(s, std::memory_order_relaxed);
        g_sem_slot_count[slot].fetch_add(1, std::memory_order_relaxed);
        const int64_t sig = g_sem_signal_ns[slot].load(std::memory_order_relaxed);
        if (sig >= t0 && sig <= now) {
            const uint64_t d = static_cast<uint64_t>(now - sig);
            g_sem_measured.fetch_add(1, std::memory_order_relaxed);
            g_sem_lat_ns.fetch_add(d, std::memory_order_relaxed);
            uint64_t m = g_sem_max_ns.load(std::memory_order_relaxed);
            while (d > m && !g_sem_max_ns.compare_exchange_weak(m, d)) {}
            g_sem_hist[d < 20000 ? 0 : d < 50000 ? 1 : d < 200000 ? 2 : d < 1000000 ? 3 : 4].fetch_add(1, std::memory_order_relaxed);
        }
        sem_report(now);
    }
    return previous;
}

int32_t OSTryWaitSemaphore(GuestAddress semaphore) {
    int32_t previous = 0;
    try_take_semaphore(semaphore.value, previous);
    return previous;
}

int32_t OSSignalSemaphore(GuestAddress semaphore) {
    const uint32_t s = semaphore.value;
    uint32_t* word = semaphore_count(s);
    uint32_t raw = __atomic_load_n(word, __ATOMIC_SEQ_CST);
    int32_t previous;
    do {
        previous = static_cast<int32_t>(__builtin_bswap32(raw));
    } while (!__atomic_compare_exchange_n(word, &raw, __builtin_bswap32(static_cast<uint32_t>(previous + 1)), true,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    if (semaphore_waiters(s).load(std::memory_order_seq_cst) != 0) {
        if (g_sem_stats) g_sem_signal_ns[(s * 0x9E3779B1u) >> 24].store(sem_now_ns(), std::memory_order_relaxed); // G144 c
        {
            KernelLock lock(kernel_mutex());
        }
        wake(s);
    }
    return previous;
}

// ------------------------------------------------------------------ event
// OSEvent: +0x0C state (0 unsignalled, 1 signalled), +0x20 mode (0 manual
// reset, 1 auto reset). As on hardware, an auto-reset event signalled while
// threads wait hands the signal to a waiter (or, for SignalAll, to every
// waiter) and stays unsignalled; it only latches when nobody waits.
struct EventWaiters {
    uint32_t waiting = 0;
    uint32_t handoffs = 0;   // single wake-ups not yet claimed
    uint64_t generation = 0; // bumped to release every current waiter
};
std::unordered_map<uint32_t, EventWaiters> g_events;

bool event_auto(uint32_t e) { return field<uint32_t>(e, 0x20) == 1u; }

// The state word is read and written atomically (nx S2-E: the title's audio
// thread spent ~2.3 % blocked on the kernel mutex in OSResetEvent, OSWaitEvent
// and OSSignalEvent). Only a signal sets it, always under the kernel mutex, so
// a waiter that sleeps after seeing 0 there is always woken; clearing it
// (a reset, or a waiter taking a latched auto-reset signal) wakes nobody and
// needs no lock, and the compare-and-swap lets just one waiter take a signal.
uint32_t* event_state(uint32_t e) { return reinterpret_cast<uint32_t*>(guest_base() + e + 0x0C); }
bool event_signalled(uint32_t e) { return __atomic_load_n(event_state(e), __ATOMIC_SEQ_CST) != 0u; }
void set_event_state(uint32_t e, uint32_t value) {
    __atomic_store_n(event_state(e), __builtin_bswap32(value), __ATOMIC_SEQ_CST);
}

// Whether the event is signalled; an auto-reset event is reset on the way.
bool take_latched(uint32_t e) {
    uint32_t* word = event_state(e);
    uint32_t raw = __atomic_load_n(word, __ATOMIC_SEQ_CST);
    if (raw == 0u) return false;
    if (!event_auto(e)) return true;
    return __atomic_compare_exchange_n(word, &raw, 0u, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}

void OSInitEvent(GuestAddress event, uint32_t signalled, uint32_t mode) {
    std::memset(event.as<uint8_t>(), 0, 0x24);
    field<uint32_t>(event.value, 0) = kEventMagic;
    field<uint32_t>(event.value, 0x0C) = signalled ? 1u : 0u;
    field<uint32_t>(event.value, 0x20) = mode;
    g_events.erase(event.value);
}

// Returns whether the event was obtained (false only on timeout).
// The predicate takes what ends the wait (a release of every waiter, a
// handoff or the latched state), so it is true only once it has taken it.
bool wait_event(KernelLock& lock, uint32_t e, const uint64_t* timeout_ns) {
    if (take_latched(e)) return true;
    if (timeout_ns != nullptr && *timeout_ns == 0) return false;
    EventWaiters& w = g_events[e];
    const uint64_t generation = w.generation;
    ++w.waiting;
    const auto ready = [&] {
        if (w.generation != generation) return true;
        if (w.handoffs > 0) {
            --w.handoffs;
            return true;
        }
        return take_latched(e);
    };
    bool obtained = true;
    if (timeout_ns != nullptr) {
        obtained = wait_until_for(lock, e, *timeout_ns, ready);
    } else {
        wait_until(lock, e, ready);
    }
    --w.waiting;
    return obtained;
}

void OSWaitEvent(GuestAddress event) {
    if (take_latched(event.value)) return;
    KernelLock lock(kernel_mutex());
    wait_event(lock, event.value, nullptr);
}

bool OSWaitEventWithTimeout(GuestAddress event, uint64_t timeout_ns) {
    if (take_latched(event.value)) return true;
    KernelLock lock(kernel_mutex());
    return wait_event(lock, event.value, &timeout_ns);
}

bool signal_event(uint32_t e, bool everyone) {
    if (event_signalled(e)) return false;
    EventWaiters& w = g_events[e];
    if (!event_auto(e)) {
        set_event_state(e, 1u);
        ++w.generation;
    } else if (w.waiting > w.handoffs) {
        if (everyone) {
            ++w.generation;
            w.handoffs = 0;
        } else {
            ++w.handoffs;
        }
    } else {
        set_event_state(e, 1u);
    }
    return w.waiting > 0;
}

// (Already signalled: a signal changes nothing, so no lock.)
void OSSignalEvent(GuestAddress event) {
    if (event_signalled(event.value)) return;
    bool do_wake = false;
    {
        KernelLock lock(kernel_mutex());
        do_wake = signal_event(event.value, false);
    }
    if (do_wake) wake(event.value);
}

void OSSignalEventAll(GuestAddress event) {
    if (event_signalled(event.value)) return;
    bool do_wake = false;
    {
        KernelLock lock(kernel_mutex());
        do_wake = signal_event(event.value, true);
    }
    if (do_wake) wake(event.value);
}

void OSResetEvent(GuestAddress event) { set_event_state(event.value, 0u); }

// ----------------------------------------------------------- message queue
// OSMessageQueue: +0x2C message array, +0x30 capacity, +0x34 first index,
// +0x38 used count. A message is four words.
constexpr uint32_t kMessageBlocking = 1;
constexpr uint32_t kMessageHighPriority = 2;

void OSInitMessageQueue(GuestAddress queue, uint32_t messages, int32_t count) {
    std::memset(queue.as<uint8_t>(), 0, 0x3C);
    field<uint32_t>(queue.value, 0) = kQueueMagic;
    field<uint32_t>(queue.value, 0x2C) = messages;
    field<uint32_t>(queue.value, 0x30) = static_cast<uint32_t>(count);
}

bool OSSendMessage(GuestAddress queue, GuestAddress message, uint32_t flags) {
    KernelLock lock(kernel_mutex());
    const uint32_t q = queue.value;
    const uint32_t capacity = field<uint32_t>(q, 0x30);
    be<uint32_t>& used = field<uint32_t>(q, 0x38);
    be<uint32_t>& first = field<uint32_t>(q, 0x34);
    if (used == capacity) {
        if (!(flags & kMessageBlocking)) return false;
        wait_until(lock, q, [&] { return used < capacity; });
    }
    uint32_t slot;
    if (flags & kMessageHighPriority) {
        // Jammed messages go in front of everything queued.
        first = (first + capacity - 1) % capacity;
        slot = first;
    } else {
        slot = (first + used) % capacity;
    }
    std::memcpy(guest_pointer(field<uint32_t>(q, 0x2C) + slot * 16), message.as<uint8_t>(), 16);
    used += 1;
    lock.unlock();
    wake(q);
    return true;
}

bool OSReceiveMessage(GuestAddress queue, GuestAddress message, uint32_t flags) {
    KernelLock lock(kernel_mutex());
    const uint32_t q = queue.value;
    const uint32_t capacity = field<uint32_t>(q, 0x30);
    be<uint32_t>& used = field<uint32_t>(q, 0x38);
    be<uint32_t>& first = field<uint32_t>(q, 0x34);
    if (used == 0u) {
        if (!(flags & kMessageBlocking)) return false;
        wait_until(lock, q, [&] { return used != 0u; });
    }
    std::memcpy(message.as<uint8_t>(), guest_pointer(field<uint32_t>(q, 0x2C) + first * 16), 16);
    first = (first + 1) % capacity;
    used -= 1;
    lock.unlock();
    wake(q);
    return true;
}

// ----------------------------------------------------------- thread queue
void OSInitThreadQueue(GuestAddress queue) { std::memset(queue.as<uint8_t>(), 0, 0x10); }

void OSSleepThread(GuestAddress queue) {
    KernelLock lock(kernel_mutex());
    const uint64_t generation = g_generations[queue.value];
    wait_until(lock, queue.value, [&] { return g_generations[queue.value] != generation; });
}

void OSWakeupThread(GuestAddress queue) {
    {
        KernelLock lock(kernel_mutex());
        ++g_generations[queue.value];
    }
    wake(queue.value);
}

} // namespace

CAFE_EXPORT(coreinit, OSDisableInterrupts, OSDisableInterrupts);
CAFE_EXPORT(coreinit, OSRestoreInterrupts, OSRestoreInterrupts);
CAFE_EXPORT(coreinit, OSInitMutex, OSInitMutex);
CAFE_EXPORT(coreinit, OSLockMutex, OSLockMutex);
CAFE_EXPORT(coreinit, OSTryLockMutex, OSTryLockMutex);
CAFE_EXPORT(coreinit, OSUnlockMutex, OSUnlockMutex);
CAFE_EXPORT(coreinit, OSInitCond, OSInitCond);
CAFE_EXPORT(coreinit, OSWaitCond, OSWaitCond);
CAFE_EXPORT(coreinit, OSSignalCond, OSSignalCond);
CAFE_EXPORT(coreinit, OSInitSemaphore, OSInitSemaphore);
CAFE_EXPORT(coreinit, OSWaitSemaphore, OSWaitSemaphore);
CAFE_EXPORT(coreinit, OSTryWaitSemaphore, OSTryWaitSemaphore);
CAFE_EXPORT(coreinit, OSSignalSemaphore, OSSignalSemaphore);
CAFE_EXPORT(coreinit, OSInitEvent, OSInitEvent);
CAFE_EXPORT(coreinit, OSWaitEvent, OSWaitEvent);
CAFE_EXPORT(coreinit, OSWaitEventWithTimeout, OSWaitEventWithTimeout);
CAFE_EXPORT(coreinit, OSSignalEvent, OSSignalEvent);
CAFE_EXPORT(coreinit, OSSignalEventAll, OSSignalEventAll);
CAFE_EXPORT(coreinit, OSResetEvent, OSResetEvent);
CAFE_EXPORT(coreinit, OSInitMessageQueue, OSInitMessageQueue);
CAFE_EXPORT(coreinit, OSSendMessage, OSSendMessage);
CAFE_EXPORT(coreinit, OSReceiveMessage, OSReceiveMessage);
CAFE_EXPORT(coreinit, OSInitThreadQueue, OSInitThreadQueue);
CAFE_EXPORT(coreinit, OSSleepThread, OSSleepThread);
CAFE_EXPORT(coreinit, OSWakeupThread, OSWakeupThread);

} // namespace cafe::os
