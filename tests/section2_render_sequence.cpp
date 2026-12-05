// Section 2: the render-thread sequence model.
//
// The drift that froze the game was not a code path anybody wrote on purpose: sequence numbers were consumed by
// commits that never executed, so a callback waiting on one of them waited forever while the renderer sat idle.
// The invariant tested here is the one that was violated: at rest, every committed number is either executed or
// explicitly dropped.
#include "gpu/callback_policy.h"
#include "gpu/render_sequence.h"

#include "harness.h"

using eot::gpu::callback_policy::CallbackAction;
using eot::gpu::callback_policy::CallbackState;
using eot::gpu::callback_policy::DecideCallback;
using eot::gpu::sequence::Tracker;

namespace {

// A tiny deterministic PRNG so a failure is reproducible from the seed printed in the test name.
struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed ? seed : 1) {}
  std::uint32_t Next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<std::uint32_t>(state >> 11);
  }
  std::uint32_t Below(std::uint32_t n) { return Next() % n; }
};

}  // namespace

TEST(Seq_CommitThenExecute_HasNoGap) {
  Tracker t;
  const std::uint64_t a = t.Commit();
  const std::uint64_t b = t.Commit();
  t.Execute(b);
  CHECK_EQ(t.LastCommitted(), b);
  CHECK_EQ(t.Executed(), b);
  CHECK_EQ(t.Unexplained(), 0u);
  CHECK(t.Reached(a));
  CHECK(t.Reached(b));
}

TEST(Seq_DroppedCommitIsNotAGap) {
  // The stopping-queue path: the number is spent without work. Once that is admitted, there is no gap to wait for.
  Tracker t;
  const std::uint64_t a = t.Commit();
  t.Drop(a);
  CHECK_EQ(t.Executed(), 0u);
  CHECK_EQ(t.Dropped(), 1u);
  CHECK_EQ(t.Unexplained(), 0u);
}

TEST(Seq_CommitWithoutExecutionIsAnUnexplainedGap) {
  // The bug, as an assertion: two numbers committed, none executed, none dropped.
  Tracker t;
  t.Commit();
  t.Commit();
  t.Execute(1);
  CHECK_EQ(t.Unexplained(), 1u);
  CHECK(!t.Reached(2));
}

TEST(Seq_DriftOfTwoMatchesTheObservedFreeze) {
  // The measured signature: "the GPU finished only N of N-1 frames" and "wanted 1218, executed 1216, drained 1".
  Tracker t;
  for (int i = 0; i < 1216; ++i)
    t.Commit();
  t.Execute(1214);
  t.Commit();
  t.Commit();
  CHECK_EQ(t.Executed(), 1214u);
  CHECK_EQ(t.LastCommitted(), 1218u);
  CHECK_EQ(t.Unexplained(), 4u);
}

TEST(Seq_ExecuteIsMonotonic) {
  Tracker t;
  t.Commit();
  t.Commit();
  t.Commit();
  t.Execute(3);
  t.Execute(1);  // a stale publish must not move the counter backwards
  CHECK_EQ(t.Executed(), 3u);
}

TEST(Seq_UnexplainedNeverExceedsCommitted) {
  for (std::uint64_t seed = 1; seed <= 200; ++seed) {
    Rng rng(seed);
    Tracker t;
    std::uint64_t committed = 0;
    for (int step = 0; step < 200; ++step) {
      switch (rng.Below(3)) {
      case 0:
        t.Commit();
        ++committed;
        break;
      case 1:
        t.Execute(committed ? 1 + rng.Below(static_cast<std::uint32_t>(committed)) : 0);
        break;
      default:
        if (committed)
          t.Drop(1 + rng.Below(static_cast<std::uint32_t>(committed)));
        break;
      }
      CHECK(t.Unexplained() <= t.LastCommitted());
      CHECK(t.Executed() <= t.LastCommitted() + 1);
    }
  }
}

TEST(Seq_NoCallbackHeldForeverUnderAnyInterleaving) {
  // The whole point of the pair: if a callback refers to work the renderer has drained, or to a number that was
  // dropped, the policy must not hold it. Random interleavings, seeded and reproducible.
  for (std::uint64_t seed = 1; seed <= 200; ++seed) {
    Rng rng(seed);
    Tracker t;
    std::uint64_t committed = 0;
    std::uint64_t executed = 0;
    for (int step = 0; step < 120; ++step) {
      const std::uint32_t action = rng.Below(4);
      if (action == 0) {
        t.Commit();
        ++committed;
      } else if (action == 1 && committed) {
        executed = 1 + rng.Below(static_cast<std::uint32_t>(committed));
        t.Execute(executed);
      } else if (action == 2 && committed) {
        t.Drop(1 + rng.Below(static_cast<std::uint32_t>(committed)));
      }
      if (!committed)
        continue;
      CallbackState cb;
      cb.blockPublished = true;
      cb.renderActive = true;
      cb.executed = t.Executed();
      cb.seq = committed;  // the worst case: wait for the very last number issued
      cb.drained = t.Executed() >= t.LastCommitted();
      cb.stalledMs = cb.drained ? 0 : 200;  // a stalled renderer is the other escape
      const CallbackAction verdict = DecideCallback(cb);
      CHECK(verdict != CallbackAction::Hold);
    }
  }
}

TEST(Seq_LaggingRendererIsWaitedForButEventuallyReleased) {
  // The distinction the policy exists for: lagging is waited out, stopped is not.
  Tracker t;
  t.Commit();
  t.Commit();
  t.Execute(1);
  CallbackState cb;
  cb.blockPublished = true;
  cb.renderActive = true;
  cb.executed = t.Executed();
  cb.seq = t.LastCommitted();
  cb.drained = false;

  cb.stalledMs = 0;
  CHECK(DecideCallback(cb) == CallbackAction::Hold);  // still moving: wait

  cb.stalledMs = 150;
  CHECK(DecideCallback(cb) == CallbackAction::Deliver);  // stopped: no wait can help
}
