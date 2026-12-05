// The emulated Z pass's queue walk: when to keep looking for the resolve, and when to give up.
//
// `DepthPrerun` waits for the scene's depth resolve to appear in the command queue, then replays the scene's draws
// depth-only and runs that resolve early. The waiting is the dangerous part: the render thread is blocking on the
// game thread, and the game thread can be blocked on the render thread, so every exit has to be bounded. Five
// give-ups, each with its own reason, and the order they are checked in is part of the behaviour:
//
//   found             -> replay (not a give-up, but checked first)
//   frame ended       -> the resolve never came this frame
//   queue full        -> the scene did not fit; leave room to finish the frame
//   game thread waits -> it is blocked on us, so waiting is deadlock
//   stalled           -> nothing new for 1 ms: it is waiting on something else
//   timed out         -> 30 ms of scanning, which cannot be a live frame
//
// The limits are passed in rather than baked so the tests can use small numbers, and so the shipping values are
// visible in one place at the call site.
#pragma once

#include <cstdint>

using u32 = uint32_t;

namespace zpass {

enum class Outcome {
  Continue,  // nothing to conclude yet: poll again
  Found,     // the resolve was located
  GiveUp,    // stop scanning and keep last frame's depth
  Stop,      // the render thread is shutting down
};

enum class GiveUp {
  None,
  FrameEnded,
  QueueFull,
  GameThreadWaiting,
  GameThreadStalled,
  TimedOut,
};

struct Limits {
  u32 queueSlots = 0;    // capacity of the ring
  u32 headroom = 16;     // slots to leave unused so the frame can still finish
  double stallMs = 1.0;  // no growth for longer than this means the producer has stopped
  double timeoutMs = 30.0;
};

struct State {
  u32 head = 0;           // the command being executed when the scan started
  u32 idx = 0;            // how far the scan has got
  bool foundCommand = false;    // the command at `idx` is the resolve being waited for
  bool sawFrameEnd = false;     // the command at `idx` is a Present
  bool producerSleeping = false;
  bool producerWaiting = false;
  bool stopped = false;
  double sinceGrowthMs = 0;     // time since the queue last grew
  double sinceStartMs = 0;      // time since the scan began
};

struct Decision {
  Outcome outcome = Outcome::Continue;
  GiveUp reason = GiveUp::None;

  bool Found() const { return outcome == Outcome::Found; }
  bool GaveUp() const { return outcome == Outcome::GiveUp; }
};

inline Decision Decide(const State &s, const Limits &l) {
  // Found first: a located resolve is the goal, and nothing below is worth checking once it is in hand.
  if (s.foundCommand)
    return {Outcome::Found, GiveUp::None};
  if (s.sawFrameEnd)
    return {Outcome::GiveUp, GiveUp::FrameEnded};
  if (s.idx - s.head >= l.queueSlots - l.headroom)
    return {Outcome::GiveUp, GiveUp::QueueFull};
  // Either of these means the game thread is blocked on the render thread: waiting here would be a deadlock, and it is
  // also why this is checked before the timers - a waiting producer will never grow the queue, so the stall timer
  // would blame the wrong thing.
  if (s.producerSleeping || s.producerWaiting)
    return {Outcome::GiveUp, GiveUp::GameThreadWaiting};
  if (s.sinceGrowthMs > l.stallMs)
    return {Outcome::GiveUp, GiveUp::GameThreadStalled};
  if (s.sinceStartMs > l.timeoutMs)
    return {Outcome::GiveUp, GiveUp::TimedOut};
  if (s.stopped)
    return {Outcome::Stop, GiveUp::None};
  return {Outcome::Continue, GiveUp::None};
}

// The text the port logs. One place, so a log line and a test cannot drift apart.
inline const char *Text(GiveUp r) {
  switch (r) {
  case GiveUp::None: return "?";
  case GiveUp::FrameEnded: return "frame ended first";
  case GiveUp::QueueFull: return "scene larger than the queue";
  case GiveUp::GameThreadWaiting: return "game thread waiting";
  case GiveUp::GameThreadStalled: return "game thread stalled";
  case GiveUp::TimedOut: return "timed out";
  }
  return "?";
}

}  // namespace zpass
