// Shipping-facing timeline hook. The arithmetic lives in frame_timeline.h and is tested without a GPU; this is only
// the clock, the cvars and the dump.
#pragma once

#include <atomic>
#include <cstdint>

#include "gpu/frame_timeline.h"

namespace fable2::tl {

using i64 = std::int64_t;
using u32 = std::uint32_t;

i64 NowNs();
bool Active();          // a capture is armed AND instrumentation is switched on
bool Instrumented();    // fable2_instrument: the whole diagnostic path can be switched off at runtime
bool RecordingDraws();  // per-draw capture explicitly asked for
u32 ThreadIndex();
void ClaimThread(u32 index);  // the render thread claims slot 1

void FrameBegin();
// A wait that has already finished (e.g. time spent acquiring a lock): recorded with explicit bounds.
void RecordWait(i64 begin, i64 end);
i64 GapThresholdNs();   // the recording threshold, so other modules do not need the cvar name
bool LockWatchEnabled();
void FrameEnd();
void PauseBegin();
void PauseEnd();

// One line at a call site; closes on every exit path with a fresh clock read.
struct Scope {
  timeline::Recorder *rec = nullptr;
  u32 index = timeline::kNone;
  explicit Scope(timeline::Kind kind);
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;
  void End();
  ~Scope();
};

}  // namespace fable2::tl
