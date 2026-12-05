// Timing the wait *before* a lock, which no existing scope records.
//
// Why: the frame timeline showed the game thread busy for 21.2 ms of a 21.75 ms frame with no gaps, but the
// per-stage counters only account for ~14.5 ms of it. The render thread holds s.mutex for its whole batch
// (15.8 ms/frame) while the game thread takes the same mutex per draw, so "the game thread is queuing, not
// computing" is the leading explanation - and it is invisible to every counter that starts timing after the lock.
#pragma once

#include <cstdint>
#include <mutex>

#include "gpu/lock_wait.h"

namespace fable2::lockwatch {

using i64 = std::int64_t;

// Defined in fable2_timeline.cpp so there is exactly one accumulator and it is reported with the frame counters.
extern lockwait::Gauge gauge;        // mutex acquisition waits
extern lockwait::Gauge render_wait;  // RenderThreadWait: the game thread waiting for the render thread to execute
extern lockwait::Gauge queue_full;   // the producer waiting for space in the render command ring
extern lockwait::Gauge upload_ring;  // the game thread waiting for the GPU to free an upload-ring slot

// Timing an arbitrary blocking call: Begin() now, End(gauge, begin) when it returns.
i64 BeginWait();
void EndWait(lockwait::Gauge &g, i64 begin);

// Drop-in for std::lock_guard on the contended mutexes. Records the acquisition wait, and puts it on the frame
// timeline as a Wait interval when it is long enough to matter (a 200 ns uncontended lock is not an event).
struct Guard {
  std::mutex *m = nullptr;
  Guard(std::mutex &mutex);
  Guard(const Guard &) = delete;
  Guard &operator=(const Guard &) = delete;
  ~Guard();
};

inline Guard Take(std::mutex &m) { return Guard(m); }

// Emits the window's totals if anything was worth reporting; called once per frame.
void ReportIfDue();

}  // namespace fable2::lockwatch
