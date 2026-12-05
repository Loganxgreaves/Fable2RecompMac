// Section 5: lock-contention accounting.
//
// The claim being tested against the game is "the game thread is queuing, not computing". That claim rests entirely
// on this arithmetic, so the arithmetic has to be right about the cases that would make it lie: negative durations,
// a window that double counts, or an average that hides a single long wait.
#include "gpu/lock_wait.h"

#include "harness.h"

using namespace lockwait;

TEST(LockWait_AddAccumulatesAttemptsAndTime) {
  Gauge g;
  g.Add(0);
  g.Add(2'000'000);
  g.Add(500'000);
  CHECK_EQ(g.frame.attempts, u64(3));
  CHECK_EQ(g.frame.waited_ns, u64(2'500'000));
  CHECK_EQ(g.frame.max_ns, u64(2'000'000));
  CHECK_EQ(g.frame.contended, u64(2));    // the zero-length acquisition is not contention
  CHECK_EQ(g.frame.over_threshold, u64(1));  // only the 2 ms one is at or above 1 ms
}

// A clock that goes backwards, or a scope that was never timed, must not subtract from the total: a negative
// contribution would silently understate contention, which is the one direction this instrument must never err in.
TEST(LockWait_NegativeDurationIsIgnoredNotSubtracted) {
  Gauge g;
  g.Add(1'000'000);
  g.Add(-5'000'000);
  CHECK_EQ(g.frame.waited_ns, u64(1'000'000));
  CHECK_EQ(g.frame.attempts, u64(2));  // still an attempt, just not a wait
  CHECK(g.frame.max_ns == 1'000'000);
}

// The average is deliberately not the reported number: 1500 instant acquisitions plus one 8 ms stall must show as a
// 8 ms stall. A mean of 5.3 us is how a framerate problem becomes invisible.
TEST(LockWait_MaxIsNotDilutedByFastAcquisitions) {
  Gauge g;
  for (int i = 0; i < 1500; ++i)
    g.Add(1000);
  g.Add(8'000'000);
  CHECK_EQ(g.frame.max_ns, u64(8'000'000));
  CHECK_EQ(g.frame.over_threshold, u64(1));
  CHECK_EQ(g.frame.attempts, u64(1501));
}

TEST(LockWait_EndFrameMovesTotalsAndClearsTheFrame) {
  Gauge g;
  g.Add(2'000'000);
  g.Add(1'000'000);
  g.EndFrame();
  CHECK_EQ(g.frame.attempts, u64(0));
  CHECK_EQ(g.frame.waited_ns, u64(0));
  CHECK_EQ(g.window.waited_ns, u64(3'000'000));
  CHECK_EQ(g.window.max_ns, u64(2'000'000));

  // A second, quieter frame keeps the window's max rather than replacing it.
  g.Add(10'000);
  g.EndFrame();
  CHECK_EQ(g.window.attempts, u64(3));
  CHECK_EQ(g.window.waited_ns, u64(3'010'000));
  CHECK_EQ(g.window.max_ns, u64(2'000'000));
}

TEST(LockWait_RolloverReturnsAndClears) {
  Gauge g;
  g.Add(3'000'000);
  g.EndFrame();
  const Stats s = g.Rollover();
  CHECK_EQ(s.waited_ns, u64(3'000'000));
  CHECK_EQ(g.window.waited_ns, u64(0));
  // The frame totals are independent of the reporting window.
  CHECK_EQ(g.frame.attempts, u64(0));
}

// The window must not be reset by a frame boundary, or a 60 Hz game would report 1/60th of the truth.
TEST(LockWait_FrameBoundaryDoesNotResetTheWindow) {
  Gauge g;
  for (int i = 0; i < 5; ++i) {
    g.Add(1'000'000);
    g.EndFrame();
  }
  CHECK_EQ(g.window.waited_ns, u64(5'000'000));
  CHECK_EQ(g.window.attempts, u64(5));
}

TEST(LockWait_ThresholdDecidesWhatIsWorthRecording) {
  CHECK(!WorthRecording(999'999, 1'000'000));
  CHECK(WorthRecording(1'000'000, 1'000'000));  // inclusive: a wait of exactly the threshold is recorded
  CHECK(WorthRecording(5'000'000, 1'000'000));
  // The threshold is configurable, and must be honoured rather than hard coded.
  CHECK(!WorthRecording(5'000'000, 10'000'000));
  Gauge g;
  g.threshold_ns = 4'000'000;
  g.Add(3'000'000);
  CHECK_EQ(g.window.over_threshold, u64(0));
  g.Add(4'000'000);
  CHECK_EQ(g.window.over_threshold, u64(1));
}

TEST(LockWait_FractionOfFrame) {
  Stats s;
  s.waited_ns = 6'400'000;
  CHECK(FractionOfFrame(s, 21'200'000) > 0.30);
  CHECK(FractionOfFrame(s, 21'200'000) < 0.31);
  CHECK_EQ(FractionOfFrame(s, 0), 0.0);   // no divide by zero
  CHECK_EQ(FractionOfFrame(s, -1), 0.0);
}

// Reset exists for the case where a capture is re-armed: stale totals would be attributed to the new window.
TEST(LockWait_ResetClearsEverything) {
  Gauge g;
  g.Add(9'000'000);
  g.EndFrame();
  g.Reset();
  CHECK_EQ(g.window.waited_ns, u64(0));
  CHECK_EQ(g.window.max_ns, u64(0));
  CHECK_EQ(g.frame.attempts, u64(0));
}
