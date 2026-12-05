// Section 9: the emulated Z pass's queue walk (see gpu/zpass_scan.h).
//
// This is the only place in the renderer where the render thread blocks waiting for the game thread, so every exit has
// to be bounded and every reason has to be the right one - a wrong give-up is a missing shadow, and a missing
// give-up is a hang. The tests are therefore about the exit conditions and, just as much, about their order: two of
// these conditions overlap (a waiting producer never grows the queue, so it also looks stalled), and blaming the
// wrong one sends the next person looking in the wrong place.
#include "gpu/zpass_scan.h"

#include "harness.h"

using namespace zpass;

namespace {

Limits Standard() {
  Limits l;
  l.queueSlots = 4096;
  l.headroom = 16;
  l.stallMs = 1.0;
  l.timeoutMs = 30.0;
  return l;
}

// A scan that has gone nowhere and seen nothing.
State Idle() {
  State s;
  s.head = 100;
  s.idx = 101;
  return s;
}

}  // namespace

TEST(Scan_LocatedResolveIsFound) {
  State s = Idle();
  s.foundCommand = true;
  const Decision d = Decide(s, Standard());
  CHECK(d.outcome == Outcome::Found);
  CHECK(d.reason == GiveUp::None);
}

TEST(Scan_FoundWinsOverEveryOtherCondition) {
  // Even with a frame end, a full queue, a waiting producer and a timeout in play, a located resolve is the answer.
  State s = Idle();
  s.foundCommand = true;
  s.sawFrameEnd = true;
  s.idx = s.head + 4095;
  s.producerWaiting = true;
  s.sinceStartMs = 1000.0;
  CHECK(Decide(s, Standard()).outcome == Outcome::Found);
}

TEST(Scan_FrameEndGivesUp) {
  State s = Idle();
  s.sawFrameEnd = true;
  const Decision d = Decide(s, Standard());
  CHECK(d.GaveUp());
  CHECK(d.reason == GiveUp::FrameEnded);
}

TEST(Scan_FrameEndIsCheckedBeforeTheQueueBound) {
  State s = Idle();
  s.sawFrameEnd = true;
  s.idx = s.head + 4095;
  CHECK(Decide(s, Standard()).reason == GiveUp::FrameEnded);
}

TEST(Scan_QueueBoundGivesUp) {
  State s = Idle();
  s.idx = s.head + (4096 - 16);  // the first index that leaves too little room
  const Decision d = Decide(s, Standard());
  CHECK(d.GaveUp());
  CHECK(d.reason == GiveUp::QueueFull);
}

TEST(Scan_QueueBoundLeavesExactlyTheHeadroom) {
  State s = Idle();
  s.idx = s.head + (4096 - 16) - 1;  // one slot short of the bound
  CHECK(Decide(s, Standard()).outcome == Outcome::Continue);
}

TEST(Scan_ProducerWaitingGivesUp) {
  State s = Idle();
  s.producerWaiting = true;
  const Decision d = Decide(s, Standard());
  CHECK(d.GaveUp());
  CHECK(d.reason == GiveUp::GameThreadWaiting);
}

TEST(Scan_ProducerSleepingGivesUpTheSameWay) {
  State s = Idle();
  s.producerSleeping = true;
  CHECK(Decide(s, Standard()).reason == GiveUp::GameThreadWaiting);
}

TEST(Scan_WaitingIsBlamedBeforeStalling) {
  // A producer waiting on us also stops growing the queue, so the stall timer fires too. "Waiting" is the true reason
  // and the actionable one; reporting "stalled" would send the next reader after the wrong thread.
  State s = Idle();
  s.producerWaiting = true;
  s.sinceGrowthMs = 5.0;
  s.sinceStartMs = 100.0;
  CHECK(Decide(s, Standard()).reason == GiveUp::GameThreadWaiting);
}

TEST(Scan_StalledProducerGivesUp) {
  State s = Idle();
  s.sinceGrowthMs = 1.5;
  const Decision d = Decide(s, Standard());
  CHECK(d.GaveUp());
  CHECK(d.reason == GiveUp::GameThreadStalled);
}

TEST(Scan_JustUnderTheStallBoundKeepsLooking) {
  State s = Idle();
  s.sinceGrowthMs = 0.99;
  CHECK(Decide(s, Standard()).outcome == Outcome::Continue);
}

TEST(Scan_StallIsBlamedBeforeTheTimeout) {
  State s = Idle();
  s.sinceGrowthMs = 2.0;
  s.sinceStartMs = 40.0;
  CHECK(Decide(s, Standard()).reason == GiveUp::GameThreadStalled);
}

TEST(Scan_TimeoutGivesUp) {
  State s = Idle();
  s.sinceGrowthMs = 0.1;  // still growing: it is a huge scene being produced, not a stalled thread
  s.sinceStartMs = 30.5;
  const Decision d = Decide(s, Standard());
  CHECK(d.GaveUp());
  CHECK(d.reason == GiveUp::TimedOut);
}

TEST(Scan_JustUnderTheTimeoutKeepsLooking) {
  State s = Idle();
  s.sinceGrowthMs = 0.1;
  s.sinceStartMs = 29.9;
  CHECK(Decide(s, Standard()).outcome == Outcome::Continue);
}

TEST(Scan_ShutdownStops) {
  State s = Idle();
  s.stopped = true;
  const Decision d = Decide(s, Standard());
  CHECK(d.outcome == Outcome::Stop);
  CHECK(!d.GaveUp());  // stopping is not a failure to find the resolve
}

TEST(Scan_ShutdownIsCheckedAfterTheTimers) {
  // Stopping is only noticed once nothing else is wrong, so a shutdown during a wait still logs the wait's reason
  // rather than hiding it.
  State s = Idle();
  s.stopped = true;
  s.sinceGrowthMs = 2.0;
  CHECK(Decide(s, Standard()).reason == GiveUp::GameThreadStalled);
}

TEST(Scan_LimitsComeFromTheCaller) {
  // Small numbers, so the tests above are readable and the shipping values live in one place.
  Limits tiny;
  tiny.queueSlots = 64;
  tiny.headroom = 4;
  tiny.stallMs = 0.25;
  tiny.timeoutMs = 2.0;
  State s = Idle();
  s.idx = s.head + 60;
  CHECK(Decide(s, tiny).reason == GiveUp::QueueFull);
  s.idx = s.head + 1;
  s.sinceGrowthMs = 0.3;
  CHECK(Decide(s, tiny).reason == GiveUp::GameThreadStalled);
  s.sinceGrowthMs = 0.1;
  s.sinceStartMs = 2.5;
  CHECK(Decide(s, tiny).reason == GiveUp::TimedOut);
}

// The log text is generated from the enum so a test and the port cannot drift apart.
TEST(Scan_ReasonsHaveTheirLoggedText) {
  CHECK(std::string(Text(GiveUp::FrameEnded)) == "frame ended first");
  CHECK(std::string(Text(GiveUp::QueueFull)) == "scene larger than the queue");
  CHECK(std::string(Text(GiveUp::GameThreadWaiting)) == "game thread waiting");
  CHECK(std::string(Text(GiveUp::GameThreadStalled)) == "game thread stalled");
  CHECK(std::string(Text(GiveUp::TimedOut)) == "timed out");
  CHECK(std::string(Text(GiveUp::None)) == "?");
}
