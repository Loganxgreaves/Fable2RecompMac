// Section 1: callback delivery policy.
//
// Each test here is named after something that actually happened to a player. The policy is not a copy of the
// port's logic - src/gpu/fable2_vblank.cpp calls exactly this function - so a test failing here means the game
// would misbehave in that situation.
#include "gpu/callback_policy.h"

#include "harness.h"

using namespace eot::gpu::callback_policy;

namespace {

// A renderer that has executed everything it was given.
CallbackState Satisfied() {
  CallbackState s;
  s.blockPublished = true;
  s.renderActive = true;
  s.executed = 100;
  s.seq = 100;
  s.drained = true;
  s.stalledMs = 0;
  s.blockWaitMs = 0;
  return s;
}

}  // namespace

TEST(DeliversWhenWorkIsExecuted) {
  CHECK(DecideCallback(Satisfied()) == CallbackAction::Deliver);
}

TEST(HoldsWhileRendererLags) {
  // Work outstanding, renderer still moving: waiting is correct, because the guest is waiting for this completion
  // and the renderer will reach it.
  CallbackState s = Satisfied();
  s.executed = 40;
  s.seq = 100;
  s.drained = false;
  s.stalledMs = 20;
  CHECK(DecideCallback(s) == CallbackAction::Hold);
}

TEST(ReleasesWhenRendererStops) {
  // The hoard freeze: the renderer had not executed a single command for 150 ms. Waiting longer cannot reach the
  // sequence, so the callback must be released.
  CallbackState s = Satisfied();
  s.executed = 1216;
  s.seq = 1218;
  s.drained = false;
  s.stalledMs = kRendererStallMs + 1;
  CHECK(DecideCallback(s) == CallbackAction::Deliver);
}

TEST(DeliversWhenDrainedButSequenceUnreachable) {
  // The measured drift: "wanted 1218, executed 1216, drained 1". The renderer had nothing left, so the sequence
  // number was un-reachable - it had been advanced for commands that never execute.
  CallbackState s = Satisfied();
  s.executed = 1216;
  s.seq = 1218;
  s.drained = true;
  s.stalledMs = 0;
  CHECK(DecideCallback(s) == CallbackAction::Deliver);
}

TEST(BlockUnpublished_DoesNotHoldForever) {
  // The near-instant freeze: the guest never published its callback block because its load was waiting on this
  // callback. Holding forever is a deadlock, so the wait is bounded.
  CallbackState s = Satisfied();
  s.blockPublished = false;
  s.blockWaitMs = kBlockWaitMs;
  CHECK(DecideCallback(s) == CallbackAction::Drop);
}

TEST(BlockUnpublished_RetriesAtLeastOnce) {
  // The data-loss bug, in the other direction: consuming the entry the moment the block was zero threw away a
  // completion that the guest may yet be waiting for.
  CallbackState s = Satisfied();
  s.blockPublished = false;
  s.blockWaitMs = 0;
  CHECK(DecideCallback(s) == CallbackAction::Hold);

  s.blockWaitMs = kBlockWaitMs - 1;
  CHECK(DecideCallback(s) == CallbackAction::Hold);
}

TEST(BlockUnpublished_DropsBeforeRenderWaitIsConsidered) {
  // An unpublished block means the guest cannot receive anything at all, so a renderer that is merely lagging must
  // not be able to hold the queue past the block deadline.
  CallbackState s = Satisfied();
  s.blockPublished = false;
  s.blockWaitMs = kBlockWaitMs + 5000;
  s.stalledMs = 0;
  s.drained = false;
  CHECK(DecideCallback(s) == CallbackAction::Drop);
}

TEST(NeverHoldsForeverForAnyInput) {
  // Property over every combination of the inputs: 'Hold' is only ever returned when there is a bound that will
  // eventually expire. This is the invariant that four freezes violated.
  for (int published = 0; published <= 1; ++published) {
    for (int active = 0; active <= 1; ++active) {
      for (int drained = 0; drained <= 1; ++drained) {
        for (uint64_t executed = 0; executed <= 2; ++executed) {
          for (uint64_t seq = 0; seq <= 2; ++seq) {
            for (int64_t stalled : {int64_t(0), kRendererStallMs}) {
              for (int64_t waited : {int64_t(0), kBlockWaitMs}) {
                CallbackState s;
                s.blockPublished = published != 0;
                s.renderActive = active != 0;
                s.drained = drained != 0;
                s.executed = executed;
                s.seq = seq;
                s.stalledMs = stalled;
                s.blockWaitMs = waited;
                const CallbackAction action = DecideCallback(s);
                if (action != CallbackAction::Hold)
                  continue;
                // A hold must be escapable: either the block deadline or the stall deadline is still ahead, and
                // time passing will change the answer.
                CHECK(waited < kBlockWaitMs || stalled < kRendererStallMs);
              }
            }
          }
        }
      }
    }
  }
}

TEST(HoldBecomesDeliverOrDropAsTimePasses) {
  // Drive the state forward only through time and assert every hold terminates.
  CallbackState s = Satisfied();
  s.blockPublished = false;
  s.executed = 5;
  s.seq = 90;
  s.drained = false;
  for (int64_t ms = 0; ms <= 4000; ++ms) {
    s.blockWaitMs = s.blockPublished ? 0 : ms;
    s.stalledMs = ms;
    const CallbackAction action = DecideCallback(s);
    if (action != CallbackAction::Hold)
      return;  // terminated
  }
  CHECK(false);  // held for four seconds: that is a freeze
}

TEST(NoRenderThreadMeansNoWait) {
  // Before the render thread exists there is no work to wait for, so nothing may be held on its behalf.
  CallbackState s = Satisfied();
  s.renderActive = false;
  s.executed = 0;
  s.seq = 50;
  s.drained = false;
  CHECK(DecideCallback(s) == CallbackAction::Deliver);
}
