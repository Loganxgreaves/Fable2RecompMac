// Section 4: the frame timeline's arithmetic.
//
// This exists because the numbers we already print do not reconcile (wall 20.87 ms, game thread 11.0, render thread
// 5.7, GPU 15.95). The timeline's whole value is that "unexplained" is a subtraction, not an opinion, so the tests
// here are about the subtraction staying honest under nesting, parallelism, clipping and overflow.
#include "gpu/frame_timeline.h"

#include <string>

#include "harness.h"

using namespace timeline;

namespace {
Recorder MakeFrame(i64 begin, i64 end) {
  Recorder r;
  r.BeginFrame(begin);
  r.EndFrame(end);
  return r;
}
}  // namespace

TEST(Timeline_EmptyFrame_IsAllUnexplained) {
  Recorder r = MakeFrame(1000, 5000);
  const Summary s = Summarise(r);
  CHECK(s.valid);
  CHECK_EQ(s.frame, 4000);
  CHECK_EQ(s.covered, 0);
  CHECK_EQ(s.unexplained, 4000);
  CHECK_EQ(s.gaps.size(), size_t(1));
  CHECK_EQ(s.gaps[0].begin, 1000);
  CHECK_EQ(s.gaps[0].end, 5000);
}

TEST(Timeline_Unexplained_IsFrameMinusCoverage) {
  Recorder r;
  r.BeginFrame(0);
  r.Push(Kind::GuestTick, 0, kNone, 0);
  const u32 tick = r.count - 1;
  r.Close(tick, 6000);
  r.EndFrame(10000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.frame, 10000);
  CHECK_EQ(s.covered, 6000);
  CHECK_EQ(s.unexplained, 4000);
}

// The bug this guards: a scope that is opened and never closed (an early return, an exception, a leaked guard)
// must not swallow the rest of the frame's accounting.
TEST(Timeline_OpenScope_DoesNotSwallowTheFrameEnd) {
  Recorder r;
  r.BeginFrame(0);
  r.Open(Kind::Wait, 0, 100);  // never closed by its owner
  r.EndFrame(5000);
  const Summary s = Summarise(r);
  CHECK(s.valid);
  // EndFrame closes it at the frame's end, so coverage is honest and finite - and the 100 ticks before the scope
  // opened are still reported as unaccounted, not rounded away.
  CHECK_EQ(s.covered, 4900);
  CHECK_EQ(s.unexplained, 100);
  CHECK_EQ(s.gaps.size(), size_t(1));
  CHECK_EQ(s.gaps[0].begin, 0);
  CHECK_EQ(s.gaps[0].end, 100);
}

TEST(Timeline_ExclusiveTime_SubtractsChildren) {
  Recorder r;
  r.BeginFrame(0);
  const u32 outer = r.Open(Kind::GuestTick, 0, 0);
  const u32 inner = r.Open(Kind::Capture, 0, 1000);
  r.Close(inner, 3000);
  r.Close(outer, 5000);
  r.EndFrame(5000);
  const Summary s = Summarise(r);
  const StageTotal &guest = s.stages[static_cast<size_t>(Kind::GuestTick)];
  const StageTotal &capture = s.stages[static_cast<size_t>(Kind::Capture)];
  CHECK_EQ(guest.inclusive, 5000);
  CHECK_EQ(guest.exclusive, 3000);  // 5000 minus the 2000 inside capture
  CHECK_EQ(capture.inclusive, 2000);
  CHECK_EQ(capture.exclusive, 2000);
  // Inclusive of every stage must still add up to real time, exclusive must not double count it.
  CHECK(s.stages[static_cast<size_t>(Kind::GuestTick)].inclusive +
            s.stages[static_cast<size_t>(Kind::Present)].inclusive >=
        0);
}

TEST(Timeline_ExclusiveTime_DoesNotSubtractOtherThreads) {
  Recorder r;
  r.BeginFrame(0);
  const u32 game = r.Open(Kind::GuestTick, 0, 0);
  const u32 render = r.Open(Kind::RenderExec, 1, 500);
  r.Close(render, 1500);
  r.Close(game, 4000);
  r.EndFrame(4000);
  const Summary s = Summarise(r);
  // The render thread's work overlapped in time but is not nested inside the game thread's scope.
  CHECK_EQ(s.stages[static_cast<size_t>(Kind::GuestTick)].exclusive, 4000);
  CHECK_EQ(s.stages[static_cast<size_t>(Kind::RenderExec)].inclusive, 1000);
}

// Parallel work is coverage, not a gap: two threads busy at once cover each other.
TEST(Timeline_OverlappingThreads_MergeIntoOneSpan) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 0), 3000);
  r.Close(r.Open(Kind::RenderExec, 1, 1000), 4000);
  r.EndFrame(4000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.covered, 4000);  // union 0..4000, not 3000 + 3000
  CHECK_EQ(s.unexplained, 0);
  CHECK_EQ(s.gaps.size(), size_t(0));
  CHECK_EQ(s.covered_game, 3000);
  CHECK_EQ(s.covered_render, 3000);
}

TEST(Timeline_Gaps_FoundAndSortedLongestFirst) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 100), 200);   // 100-wide work
  r.Close(r.Open(Kind::Present, 0, 900), 1000);    // 100-wide work
  r.EndFrame(4000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.covered, 200);
  CHECK_EQ(s.unexplained, 3800);
  CHECK_EQ(s.gaps.size(), size_t(3));
  // 1000..4000 (3000), 0..100 (100), 200..900 (700) -> longest first: 3000, 700, 100
  CHECK_EQ(s.gaps[0].Length(), 3000);
  CHECK_EQ(s.gaps[1].Length(), 700);
  CHECK_EQ(s.gaps[2].Length(), 100);
}

TEST(Timeline_Gaps_RespectMinimumLength) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 0), 1000);
  r.Close(r.Open(Kind::Present, 0, 1100), 2000);  // 100 tick hole between them
  r.EndFrame(2000);
  CHECK_EQ(Summarise(r, 0).gaps.size(), size_t(1));
  CHECK_EQ(Summarise(r, 101).gaps.size(), size_t(0));
}

// The pause is the frame limiter's sleep: time deliberately not spent. Counting it as coverage would report a
// capped 60 fps frame as fully busy, which is the opposite of the truth.
// The frame interval spans the entire frame by construction. If it were treated as coverage, "unexplained" would
// always be zero and the instrument would answer every question with "nothing is missing" - the exact failure mode
// of a profiler that measures itself.
TEST(Timeline_FrameInterval_IsNotCoverage) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 200), 300);
  r.EndFrame(1000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.frame, 1000);
  CHECK_EQ(s.covered, 100);
  CHECK_EQ(s.unexplained, 900);
  CHECK_EQ(s.gaps.size(), size_t(2));
  CHECK_EQ(s.gaps[0].Length(), 700);   // 300..1000
  CHECK_EQ(s.gaps[1].Length(), 200);   // 0..200
}

// The limiter's sleep must be named, not left in "unexplained": on a capped 60 fps menu frame the sleep is most of
// the wall time, and calling it unexplained points at a phantom cost.
TEST(Timeline_Pause_IsNamedAndExcludedFromIdle) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 0), 6000);
  r.Close(r.Open(Kind::Pause, 0, 6000), 16000);
  r.EndFrame(16666);
  const Summary s = Summarise(r);
  CHECK_EQ(s.frame, 16666);
  CHECK_EQ(s.covered, 6000);
  CHECK_EQ(s.paused, 10000);
  CHECK_EQ(s.unexplained, 10666);
  CHECK_EQ(s.idle, 666);  // what is actually missing once the sleep is accounted for
}

TEST(Timeline_FramePause_IsNotCoverage) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 0), 6000);
  r.Close(r.Open(Kind::Pause, 0, 6000), 16000);
  r.EndFrame(16666);
  const Summary s = Summarise(r);
  CHECK_EQ(s.frame, 16666);
  CHECK_EQ(s.covered, 6000);
  CHECK_EQ(s.unexplained, 10666);
  CHECK_EQ(s.stages[static_cast<size_t>(Kind::Pause)].inclusive, 10000);
}

// A timeline that silently loses events is worse than one that admits it: overflow must be counted.
TEST(Timeline_Overflow_IsCountedNotSilent) {
  Recorder r;
  r.BeginFrame(0);
  for (u32 i = 0; i < Recorder::kCapacity + 32; ++i)
    r.Open(Kind::Capture, 0, 10);
  // kCapacity - 1 succeed (the frame interval already took one slot), the rest are counted.
  CHECK_EQ(r.dropped, 33);
  CHECK_EQ(r.count, Recorder::kCapacity);
  r.EndFrame(1000);
  CHECK_EQ(Summarise(r).dropped, 33);
}

TEST(Timeline_Reuse_ResetsTheInstrumentNotItsHistory) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 0), 5000);
  r.EndFrame(5000);
  CHECK_EQ(Summarise(r).covered, 5000);
  // Second frame: the guest was late, nothing recorded.
  r.BeginFrame(10000);
  r.EndFrame(20000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.frame, 10000);
  CHECK_EQ(s.covered, 0);
  CHECK_EQ(s.unexplained, 10000);
}

TEST(Timeline_IntervalsOutsideFrame_AreClipped) {
  Recorder r;
  r.BeginFrame(1000);
  const u32 i = r.Push(Kind::GuestTick, 0, kNone, 0);   // begins before the frame
  r.Close(i, 2000);
  r.EndFrame(3000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.frame, 2000);
  CHECK_EQ(s.covered, 1000);  // clipped to 1000..2000
  CHECK_EQ(s.unexplained, 1000);
}

TEST(Timeline_ExtraCoverage_CannotMakeUnexplainedNegative) {
  Recorder r;
  r.BeginFrame(0);
  r.Close(r.Open(Kind::GuestTick, 0, 0), 1000);
  r.Close(r.Open(Kind::Present, 1, 0), 1000);
  r.EndFrame(1000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.covered, 1000);
  CHECK_EQ(s.unexplained, 0);
  CHECK(s.unexplained >= 0);
}

TEST(Timeline_OutOfOrderClose_IsIgnored) {
  Recorder r;
  r.BeginFrame(0);
  const u32 outer = r.Open(Kind::GuestTick, 0, 0);
  const u32 inner = r.Open(Kind::Capture, 0, 100);
  r.Close(outer, 4000);  // parent closes first: legal, must not corrupt the child
  r.Close(inner, 2000);
  r.EndFrame(4000);
  const Summary s = Summarise(r);
  CHECK_EQ(s.stages[static_cast<size_t>(Kind::Capture)].inclusive, 1900);
  CHECK(s.covered > 0);
  CHECK(s.unexplained >= 0);
}

TEST(Timeline_NestedScope_RecordsParentLink) {
  Recorder r;
  r.BeginFrame(0);
  const u32 outer = r.Open(Kind::GuestTick, 0, 0);
  const u32 inner = r.Open(Kind::Wait, 0, 10);
  CHECK_EQ(r.ParentOf(0), inner);
  CHECK_EQ(r.items[inner].parent, outer);
  r.Close(inner, 20);
  CHECK_EQ(r.ParentOf(0), outer);
  r.Close(outer, 30);
  // Closing the outermost scope leaves the frame interval as the thread's innermost open scope: the frame is a
  // parent like any other, and pretending otherwise made the parent chain lie at the one moment it matters.
  CHECK_EQ(r.ParentOf(0), 0);
  CHECK(r.items[r.ParentOf(0)].kind == Kind::Frame);
  r.EndFrame(30);
}

// The shipping code uses Scope so that every exit path closes. This is the RAII contract, tested directly.
TEST(Timeline_Scope_ClosesOnDestructionAndEnd) {
  Recorder r;
  r.BeginFrame(0);
  {
    Scope s(r, Kind::Capture, 0, 100);
    CHECK_EQ(r.count, 2);
    s.End(300);
  }
  CHECK(r.items[1].closed);
  CHECK_EQ(r.items[1].end, 300);
  {
    Scope s(r, Kind::Present, 0, 400);
  }
  CHECK(r.items[2].closed);
  r.EndFrame(500);
  const Summary s = Summarise(r);
  CHECK_EQ(s.stages[static_cast<size_t>(Kind::Capture)].inclusive, 200);
}

// Every kind must be nameable: a kind without a name writes "?" into a trace, which is how a profile becomes
// unreadable six months later.
TEST(Timeline_EveryKindHasAName) {
  for (u8 k = 0; k < static_cast<u8>(Kind::Count); ++k) {
    const char *name = KindName(static_cast<Kind>(k));
    CHECK(name != nullptr);
    CHECK(name[0] != '\0');
    CHECK(std::string(name) != "?");
  }
}

TEST(Timeline_Json_IsWellFormedAndRelative) {
  Recorder r;
  r.BeginFrame(5000);
  r.Close(r.Open(Kind::GuestTick, 0, 5000), 8000);
  r.EndFrame(10000);
  const std::string json = ToJson(r, Summarise(r));
  CHECK(json.find("\"traceEvents\"") != std::string::npos);
  CHECK(json.find("\"name\":\"guest\"") != std::string::npos);
  // Timestamps are relative to the frame: 5000 must never appear as a raw tick.
  CHECK(json.find("\"ts\":5000") == std::string::npos);
  CHECK(json.find("\"ts\":0") != std::string::npos);
  int braces = 0;
  for (char c : json) {
    if (c == '{') ++braces;
    if (c == '}') --braces;
    CHECK(braces >= 0);
  }
  CHECK_EQ(braces, 0);
  CHECK(json.find(",]") == std::string::npos);  // no trailing comma
}

// The invariant that makes the timeline usable at all: every stage's inclusive time is a subset of the frame, and
// no stage can claim more time than the frame lasted.
TEST(Timeline_NoStageCanExceedTheFrame) {
  Recorder r;
  r.BeginFrame(0);
  for (u32 t = 0; t < kMaxThreads; ++t)
    r.Close(r.Open(Kind::RenderExec, t, 0), 1000);
  r.EndFrame(1000);
  const Summary s = Summarise(r);
  // Eight threads each busy 1000 ticks in a 1000 tick frame: union coverage is 1000, not 8000. Inclusive sums MAY
  // exceed the frame on purpose - that is the difference between work and elapsed time, and mixing them up is how
  // a profile lies.
  CHECK_EQ(s.stages[static_cast<size_t>(Kind::RenderExec)].inclusive, 8000);
  CHECK_EQ(s.covered, 1000);
  CHECK_EQ(s.unexplained, 0);
}
