// Lock contention accounting.
//
// The frame timeline showed the game thread busy for 21.2 ms of a 21.75 ms frame with no gaps, and the existing
// per-stage counters only account for ~14.5 ms of it. The render thread holds s.mutex for the whole of its batch
// execution (15.8 ms/frame), while the game thread takes the same mutex per draw - so a plausible explanation for
// the missing ~6.7 ms is that the game thread is not computing, it is queuing.
//
// Averages cannot show that, and neither can a single interval: what is needed is the wait *before* the lock, which
// no existing scope records. This header is the arithmetic for that measurement, kept pure so it can be tested
// without a GPU or a mutex.
#pragma once

#include <algorithm>
#include <cstdint>

namespace lockwait {

using i64 = std::int64_t;
using u64 = std::uint64_t;
using u32 = std::uint32_t;

struct Stats {
  u64 attempts = 0;      // lock acquisitions timed
  u64 contended = 0;     // of those, how many waited at all beyond the threshold
  u64 waited_ns = 0;     // total time spent waiting
  u64 max_ns = 0;        // longest single wait
  u64 over_threshold = 0;  // waits at or above the recording threshold
};

// A small accumulator that can roll over a reporting window. The point is to answer "how much of the frame was
// spent queuing", so it reports the sum and the worst case, not an average: one 8 ms wait and 1500 instant ones
// mean very different things, and an average hides exactly the one that hurts.
struct Gauge {
  static constexpr i64 kDefaultThresholdNs = 1'000'000;  // 1 ms: below this, noise

  Stats window;   // everything since the last Rollover
  Stats frame;    // everything in the frame currently being measured
  i64 threshold_ns = kDefaultThresholdNs;

  void Add(i64 waited_ns) {
    // A clock that went backwards (or a scope that was never timed) must not poison the sum.
    if (waited_ns < 0)
      waited_ns = 0;
    ++frame.attempts;
    frame.waited_ns += static_cast<u64>(waited_ns);
    frame.max_ns = std::max(frame.max_ns, static_cast<u64>(waited_ns));
    if (waited_ns > 0)
      ++frame.contended;
    if (waited_ns >= threshold_ns) {
      ++frame.over_threshold;
      ++window.over_threshold;
    }
  }

  // Moves the frame's totals into the reporting window and clears the frame.
  void EndFrame() {
    window.attempts += frame.attempts;
    window.contended += frame.contended;
    window.waited_ns += frame.waited_ns;
    window.max_ns = std::max(window.max_ns, frame.max_ns);
    frame = Stats{};
  }

  Stats Rollover() {
    Stats out = window;
    window = Stats{};
    return out;
  }

  void Reset() {
    window = Stats{};
    frame = Stats{};
  }
};

// Whether a wait is long enough to be worth an interval in the frame timeline. Recording every uncontended lock
// would fill the recorder with nanoseconds of nothing and hide the waits that matter.
inline bool WorthRecording(i64 waited_ns, i64 threshold_ns) { return waited_ns >= threshold_ns; }

// Per-attempt share of the window, as a fraction of the frame time. Useful for reporting: "the game thread spent
// 6.4 ms of its 21.2 ms frame waiting for the render thread" is the sentence this exists to produce.
inline double FractionOfFrame(const Stats &s, i64 frame_ns) {
  if (frame_ns <= 0)
    return 0.0;
  return static_cast<double>(s.waited_ns) / static_cast<double>(frame_ns);
}

}  // namespace lockwait
