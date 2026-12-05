// Callback delivery policy, separated from the vblank thread so it can be tested without a GPU.
//
// Every freeze seen in this area came from a decision made here, from a handful of integers. Keeping the decision
// in a pure function means a test can assert it, and - more importantly - means the code the tests exercise is the
// code the game runs. No plume, no rex, no Metal: this header must stay includable from a plain test binary.
#pragma once

#include <cstdint>

namespace eot::gpu::callback_policy {

// How long the renderer may make no progress at all before a held callback is released anyway. Lagging is fine and
// must be waited out; not moving at all is a deadlock, and no amount of waiting fixes it.
inline constexpr int64_t kRendererStallMs = 150;

// How long a callback may sit waiting for the guest to publish its callback block. Dropping immediately loses a
// completion the guest may be waiting for (the data-loss bug); holding forever deadlocks, because the guest does
// not publish the block until its load finishes and that load is waiting on this callback (the near-instant
// freeze). A dropped callback is recoverable - the guest re-posts on a later frame - so the wait is bounded.
inline constexpr int64_t kBlockWaitMs = 130;

struct CallbackState {
  bool blockPublished = true;  // guest has published device + 10900
  bool renderActive = false;   // a render thread exists to lag behind
  uint64_t executed = 0;       // commands the renderer has executed
  uint64_t seq = 0;            // sequence this callback refers to
  bool drained = false;        // renderer has no work outstanding
  int64_t stalledMs = 0;       // how long the renderer has made no progress
  int64_t blockWaitMs = 0;     // how long this callback has waited for the block
};

enum class CallbackAction {
  Deliver,  // hand it to the guest now
  Hold,     // leave it queued and try again next vblank
  Drop,     // consume it without delivering
};

inline CallbackAction DecideCallback(const CallbackState &s) {
  // The guest cannot receive anything yet. Retry, but not forever: whatever it is waiting for may depend on us
  // giving up.
  if (!s.blockPublished)
    return s.blockWaitMs >= kBlockWaitMs ? CallbackAction::Drop : CallbackAction::Hold;

  // Wait for the work this callback refers to, but only while the renderer is actually moving. Two waits are known
  // to be wrong: waiting for the sequence alone deadlocks (the guest waits for this callback before submitting the
  // work that would reach it), and waiting for the queue to drain never finishes when the queue holds partial work
  // that is never executed (measured: "wanted 1218, executed 1216, drained 1").
  if (s.renderActive && s.executed < s.seq) {
    if (!s.drained && s.stalledMs < kRendererStallMs)
      return CallbackAction::Hold;
    return CallbackAction::Deliver;
  }

  return CallbackAction::Deliver;
}

}  // namespace eot::gpu::callback_policy
