// Render-queue sequence accounting.
//
// The freeze chain in docs/FREEZE-ROOT-CAUSE.md ends here: a callback waits for sequence N, the renderer executes
// everything it has and stops at N-2, and nothing ever reaches N because those numbers were consumed by commands
// that never execute. Waiting harder could never help - the number was spent, not pending.
//
// So there are three fates for a sequence number, and they must be counted separately:
//   Commit   - allocated to a command
//   Execute  - the renderer ran it
//   Drop     - deliberately consumed without execution (the queue is stopping)
// Anything else is "unexplained": a gap that no code path admits to creating. That is the bug, and it is now
// measurable instead of inferred from the fact that a callback could not be delivered.
//
// Pure: no plume, rex or Metal, so a model test can drive it without threads.
#pragma once

#include <atomic>
#include <cstdint>

namespace eot::gpu::sequence {

class Tracker {
 public:
  std::uint64_t Commit() { return next_++; }

  void Execute(std::uint64_t seq) {
    std::uint64_t current = executed_.load(std::memory_order_relaxed);
    while (current < seq &&
           !executed_.compare_exchange_weak(current, seq, std::memory_order_release,
                                            std::memory_order_relaxed)) {
    }
  }

  void Drop(std::uint64_t seq) {
    dropped_.fetch_add(1, std::memory_order_relaxed);
    highest_dropped_.store(seq, std::memory_order_relaxed);
  }

  std::uint64_t LastCommitted() const { return next_ - 1; }
  std::uint64_t Executed() const { return executed_.load(std::memory_order_acquire); }
  std::uint64_t Dropped() const { return dropped_.load(std::memory_order_relaxed); }

  // Sequence numbers that were committed and neither executed nor dropped. Zero at rest is the invariant; every
  // non-zero value measured in this port has been a real accounting hole.
  std::uint64_t Unexplained() const {
    const std::uint64_t last = LastCommitted();
    const std::uint64_t executed = Executed();
    const std::uint64_t dropped = Dropped();
    return last > executed + dropped ? last - executed - dropped : 0;
  }

  bool Reached(std::uint64_t seq) const { return Executed() >= seq; }

 private:
  std::atomic<std::uint64_t> executed_{0};
  std::atomic<std::uint64_t> dropped_{0};
  std::atomic<std::uint64_t> highest_dropped_{0};
  std::uint64_t next_ = 1;  // producer-side only: the game thread allocates
};

}  // namespace eot::gpu::sequence
