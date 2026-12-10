// gpu/native_frame.h
// The frame tape: one frame of the port's own commands, kept in memory so it can be re-executed.
//
// Why this exists (docs/NATIVE-RENDERER-PLAN.md, M0): every experiment in this project costs a boot (~21 s to the
// title, 44-70 s to the world) while a code change costs 4.2 s to build. The tape breaks that ratio. Record a frame
// once, then re-execute it as often as needed - the renderer work that follows (M1-M3) is verified against a frame
// that costs nothing to reproduce.
//
// The tape is deliberately the port's *executed command sequence*, not a scene description. The Bevy hybrid already
// paid for that lesson (docs/BEVY-HYBRID-PLAN.md): 96.6% of a live frame's vertices are synthesised by the guest's
// vertex shaders, so anything that tries to describe the scene instead of recording the commands has to reimplement
// the game. A command tape re-executes it.
//
// Pure on purpose: no plume, no rex, no Metal, and templated on the command type, so tools/build/tests can drive the
// policy with a fake command and the shipping build instantiates it with its own `RenderCommand`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace eot::gpu::native {

// What the tape calls a command. The shipping enum (RenderCommandType) is declared in render_thread.h, which pulls in
// plume and rex; the mapping is one switch in render_thread.cpp so the tape itself stays portable.
enum class Kind : std::uint8_t {
  Draw = 0,     // a guest draw, replayed by ReplayDrawLocked
  Clear,        // a guest clear, by ReplayClearLocked
  Resolve,      // a resolve/derive, by ReplayResolveLocked
  Present,      // the frame's present, by PresentLocked
  Other,        // bookkeeping the guest's liveness depends on (queries, unlocks, retires)
};

// What the render thread does with a *live* command while replay is on.
//
// The split is not cosmetic. The tape supplies the picture, so the guest's own Draw/Clear/Resolve/Present must be
// consumed without being executed - that is the `Drop` fate render_sequence.h already defines ("deliberately consumed
// without execution"), so the tracker's unexplained count stays zero. But the bookkeeping commands must still run:
// occlusion queries are how the guest decides what is visible (dropping them parks the guest, which then looks exactly
// like a freeze), and `Retire` is how the port's host buffers are parked - dropping it leaks the buffer pool.
enum class ReplayAction : std::uint8_t {
  ExecuteLive = 0,  // run it: queries, unlocks, retires
  DropLive,         // consume its sequence number without executing; the tape draws instead
};

inline ReplayAction ReplayActionFor(Kind kind) {
  switch (kind) {
  case Kind::Draw:
  case Kind::Clear:
  case Kind::Resolve:
  case Kind::Present:
    return ReplayAction::DropLive;
  case Kind::Other:
    return ReplayAction::ExecuteLive;
  }
  return ReplayAction::ExecuteLive;
}

// What the replayer does with a *taped* command.
enum class TapeAction : std::uint8_t {
  Replay = 0,  // re-execute it
  Skip,        // the live frame deliberately skipped it (see `suppressed`), or it is bookkeeping
};

struct Stats {
  std::uint64_t frames_recorded = 0;
  std::uint64_t commands = 0;       // in the tape currently held
  std::uint64_t bytes = 0;          // size of the tape currently held
  std::uint64_t suppressed = 0;     // commands the live frame skipped
  std::uint64_t record_us = 0;      // copy cost of the last recorded frame
  std::uint64_t replay_us = 0;      // wall clock of the last replay
  std::uint64_t replays = 0;
  bool truncated = false;           // the frame did not fit; the tape is NOT a whole frame
  bool complete = false;            // a Present was recorded, so the tape ends where the frame ends
};

// One entry: the command by value, plus the decision the live frame made about it.
template <class Cmd>
struct Entry {
  Cmd cmd;
  bool suppressed = false;
};

// A whole frame's commands. `Append` is the hot path: when disarmed nothing calls it, and when armed it is one copy
// per command (the DrawPacket is ~13 KB because each carries its own device-state window, so a 2 500-command frame is
// ~32 MB - acceptable once, which is exactly how the tape is used).
template <class Cmd>
class FrameTape {
 public:
  void Clear() {
    entries_.clear();
    stats_ = Stats{};
    open_ = true;
    overflowed_ = false;
  }

  // A frame that overflowed must not be replayed as if it were whole: the picture would be missing draws and the
  // difference would be blamed on the renderer. `truncated` is sticky until the next Clear() and is reported.
  bool Append(const Cmd &cmd, bool suppressed = false) {
    if (!open_) {
      open_ = true;
      entries_.clear();
      stats_ = Stats{};
      overflowed_ = false;
    }
    if (stats_.commands >= capacity_) {
      overflowed_ = true;
      stats_.truncated = true;
      ++stats_.commands;
      return false;
    }
    entries_.push_back(Entry<Cmd>{cmd, suppressed});
    ++stats_.commands;
    stats_.suppressed += suppressed ? 1 : 0;
    stats_.bytes = entries_.size() * sizeof(Entry<Cmd>);
    return true;
  }

  // The last appended entry was skipped by the live frame. Used by the Z pass's late-resolve suppression, which is a
  // decision the packet does not carry: re-executing that resolve would draw MORE than the live frame did and the
  // parity test would chase a difference that only exists because it was told to.
  bool MarkLastSuppressed() {
    if (entries_.empty() || entries_.back().suppressed)
      return false;
    entries_.back().suppressed = true;
    ++stats_.suppressed;
    return true;
  }

  void EndFrame(bool saw_present) {
    open_ = false;
    stats_.complete = saw_present && !overflowed_;
    ++stats_.frames_recorded;
  }

  bool Empty() const { return entries_.empty(); }
  bool Complete() const { return stats_.complete; }
  const std::vector<Entry<Cmd>> &entries() const { return entries_; }
  const Stats &stats() const { return stats_; }
  Stats &stats() { return stats_; }
  // Reserve, not just set: without it the vector reallocates while recording and copies the whole tape on every
  // doubling. Measured: 27 172 us to record a 30 MB frame, which is the allocator, not the copy - the same mistake as
  // the "10 000 buffers a frame" episode in RUST-METAL-DIRECTION.md, one layer down.
  void set_capacity(std::size_t commands) {
    capacity_ = commands ? commands : 1;
    entries_.reserve(capacity_);
  }
  std::size_t capacity() const { return capacity_; }

  // Replay is a straight walk: the entries are already in execution order (the live frame's sort order included), so
  // there is nothing to re-derive. A reordering here would silently change the picture under a "no change" experiment.
  template <class Fn>
  std::uint64_t Replay(Fn &&fn) const {
    std::uint64_t replayed = 0;
    for (const Entry<Cmd> &e : entries_) {
      if (e.suppressed)
        continue;
      fn(e.cmd);
      ++replayed;
    }
    return replayed;
  }

 private:
  std::vector<Entry<Cmd>> entries_;
  Stats stats_;
  std::size_t capacity_ = 8192;
  bool open_ = false;
  bool overflowed_ = false;
};

// When a recording may begin.
//
// Found by measurement, not by reasoning: the first version armed wherever the render thread happened to be, recorded
// 308 of ~2 700 commands, and replayed a strip of sky. A tape that starts mid-frame is a partial frame wearing the
// frame's name, and every number taken from it is wrong. So an arm always waits for the *next* Present: the tape then
// starts at the first command after it.
class Recorder {
 public:
  enum class Verdict : std::uint8_t {
    Idle = 0,      // nothing to record
    StartAppend,   // first command of a new frame: clear the tape, then append this
    Append,        // append to the frame in progress
    AppendClose,   // append, then the frame is whole
  };

  // A rising edge: record `frames` frames, starting at the next frame boundary.
  void Arm(int frames) {
    remaining_ = frames > 0 ? frames : 0;
    waiting_ = remaining_ > 0;
    recording_ = false;
  }

  void Cancel() {
    remaining_ = 0;
    waiting_ = false;
    recording_ = false;
  }

  bool waiting_for_boundary() const { return waiting_; }
  bool recording() const { return recording_; }
  int remaining() const { return remaining_; }

  Verdict OnCommand(Kind kind) {
    if (waiting_) {
      // The Present that ends the *previous* frame is the boundary marker, not part of the new frame.
      if (kind == Kind::Present)
        waiting_ = false;
      return Verdict::Idle;
    }
    if (remaining_ <= 0)
      return Verdict::Idle;
    if (!recording_) {
      recording_ = true;
      if (kind == Kind::Present) {
        // A frame whose only command is its present. Degenerate but reachable, and it must close rather than sit
        // armed forever waiting for a boundary that has already passed.
        recording_ = false;
        --remaining_;
        return Verdict::AppendClose;
      }
      return Verdict::StartAppend;
    }
    if (kind != Kind::Present)
      return Verdict::Append;
    recording_ = false;
    --remaining_;
    return Verdict::AppendClose;
  }

 private:
  int remaining_ = 0;
  bool waiting_ = false;
  bool recording_ = false;
};

inline const char *KindName(Kind kind) {
  switch (kind) {
  case Kind::Draw: return "draw";
  case Kind::Clear: return "clear";
  case Kind::Resolve: return "resolve";
  case Kind::Present: return "present";
  case Kind::Other: return "other";
  }
  return "?";
}

// One line, for the log. Reports the armed cost out loud: a diagnostic that is silently expensive is how this project
// lost a week to a `[resolvevis]` flood (882 lines a second, 689 MB in a session).
inline std::string FormatTapeStats(const Stats &s) {
  return "frames " + std::to_string(s.frames_recorded) + ", " + std::to_string(s.commands) + " commands, " +
         std::to_string(s.bytes >> 20) + " MB, " + std::to_string(s.record_us) + " us/copy, " +
         std::to_string(s.replays) + " replays (" + std::to_string(s.replay_us) + " us last), " +
         std::to_string(s.suppressed) + " suppressed" + (s.truncated ? ", TRUNCATED" : "") +
         (s.complete ? "" : ", INCOMPLETE (no present)");
}

}  // namespace eot::gpu::native
