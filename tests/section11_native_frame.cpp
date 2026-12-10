// Section 11: the frame tape - record a frame's commands, then re-execute them (see gpu/native_frame.h)
//
// This is the instrument the renderer work depends on (docs/NATIVE-RENDERER-PLAN.md, M0): every experiment stops
// costing a 44-70 s boot. The tape is not a scene description - it is the port's own executed command sequence, so
// what has to be tested is not "does it describe the frame" but the decisions around it:
//
//   * an overflowing tape is not a whole frame, and must never be replayed as one;
//   * a command the live frame deliberately skipped is skipped on replay too (or the parity test chases a difference
//     it created itself);
//   * the guest's live commands are consumed without execution, but its bookkeeping is not (queries and retires are
//     how the guest stays alive and how the buffer pool is drained).
//
// The tape is templated on its command type, so this file drives it with a fake and never links plume, rex or Metal.
#include "gpu/native_frame.h"

#include "harness.h"

using namespace eot::gpu::native;

namespace {

// A stand-in for RenderCommand: the tape copies by value and never looks inside.
struct FakeCommand {
  int type = 0;
  int id = 0;
  char pad[32] = {};
};

FakeCommand Cmd(int type, int id) {
  FakeCommand c;
  c.type = type;
  c.id = id;
  return c;
}

FrameTape<FakeCommand> Tape(std::size_t capacity) {
  FrameTape<FakeCommand> t;
  t.set_capacity(capacity);
  t.Clear();
  return t;
}

// Replay collects the commands it was given, in order, so order and suppression are both observable.
std::vector<int> Replayed(const FrameTape<FakeCommand> &t) {
  std::vector<int> seen;
  t.Replay([&](const FakeCommand &c) { seen.push_back(c.id); });
  return seen;
}

}  // namespace

TEST(tape_records_in_execution_order) {
  auto t = Tape(8);
  for (int i = 0; i < 5; ++i)
    CHECK(t.Append(Cmd(0, i)));
  t.EndFrame(true);
  const std::vector<int> got = Replayed(t);
  CHECK_EQ(got.size(), 5u);
  for (int i = 0; i < 5; ++i)
    CHECK_EQ(got[i], i);
}

TEST(tape_overflow_is_sticky_and_never_a_whole_frame) {
  auto t = Tape(3);
  CHECK(t.Append(Cmd(0, 0)));
  CHECK(t.Append(Cmd(0, 1)));
  CHECK(t.Append(Cmd(0, 2)));
  CHECK(!t.Append(Cmd(0, 3)));  // over capacity
  CHECK(t.stats().truncated);
  // A present after an overflow must not make it look whole: a partial frame replayed as if it were the frame is
  // how a missing-draw artefact gets blamed on the renderer.
  t.Append(Cmd(3, 99));
  t.EndFrame(true);
  CHECK(!t.Complete());
  CHECK(t.stats().truncated);
}

TEST(tape_without_a_present_is_incomplete) {
  auto t = Tape(8);
  CHECK(t.Append(Cmd(0, 1)));
  t.EndFrame(false);
  CHECK(!t.Complete());
}

TEST(tape_marked_suppressed_is_not_replayed) {
  auto t = Tape(8);
  CHECK(t.Append(Cmd(0, 1)));
  CHECK(t.Append(Cmd(2, 2)));  // a resolve
  CHECK(t.MarkLastSuppressed());
  // Marking the same entry again must not double-count: the counter is what the report shows.
  CHECK(!t.MarkLastSuppressed());
  CHECK(t.Append(Cmd(0, 3)));
  t.EndFrame(true);
  const std::vector<int> got = Replayed(t);
  CHECK_EQ(got.size(), 2u);
  CHECK_EQ(got[0], 1);
  CHECK_EQ(got[1], 3);
  CHECK_EQ(t.stats().suppressed, 1u);
}

TEST(tape_mark_suppressed_on_empty_tape_is_refused) {
  auto t = Tape(4);
  CHECK(!t.MarkLastSuppressed());
  CHECK_EQ(t.stats().suppressed, 0u);
}

TEST(tape_stats_report_the_armed_cost) {
  auto t = Tape(64);
  CHECK(t.Append(Cmd(0, 1)));
  CHECK(t.Append(Cmd(1, 2)));
  t.EndFrame(true);
  CHECK_EQ(t.stats().commands, 2u);
  CHECK_EQ(t.stats().frames_recorded, 1u);
  CHECK_EQ(t.stats().bytes, 2u * sizeof(Entry<FakeCommand>));
  const std::string line = FormatTapeStats(t.stats());
  CHECK(line.find("2 commands") != std::string::npos);
  CHECK(line.find("TRUNCATED") == std::string::npos);
  CHECK(line.find("INCOMPLETE") == std::string::npos);
}

TEST(tape_reports_truncation_and_incompleteness_in_words) {
  Stats s;
  s.truncated = true;
  s.complete = false;
  const std::string line = FormatTapeStats(s);
  CHECK(line.find("TRUNCATED") != std::string::npos);
  CHECK(line.find("INCOMPLETE") != std::string::npos);
}

// The replay decision is a policy, and getting it backwards is a hang, not a wrong pixel: dropping the guest's
// occlusion queries parks the game thread (which then looks like a freeze), and dropping `Retire` leaks the port's
// host buffer pool. So it is asserted per kind rather than "mostly".
TEST(replay_drops_the_picture_and_keeps_the_bookkeeping) {
  CHECK(ReplayActionFor(Kind::Draw) == ReplayAction::DropLive);
  CHECK(ReplayActionFor(Kind::Clear) == ReplayAction::DropLive);
  CHECK(ReplayActionFor(Kind::Resolve) == ReplayAction::DropLive);
  CHECK(ReplayActionFor(Kind::Present) == ReplayAction::DropLive);
  CHECK(ReplayActionFor(Kind::Other) == ReplayAction::ExecuteLive);
}

TEST(kind_names_cover_every_kind) {
  for (Kind k : {Kind::Draw, Kind::Clear, Kind::Resolve, Kind::Present, Kind::Other})
    CHECK(std::string(KindName(k)) != "?");
}

// --- where a recording may start -------------------------------------------------------------------------------
//
// The first real tape in this port recorded 308 of ~2 700 commands and replayed a strip of sky, because the arm took
// effect wherever the render thread happened to be - three quarters of the way into a frame. These tests pin the rule
// that came out of it: an arm waits for a frame boundary, and the boundary is the Present that ends the *previous*
// frame.
using Verdict = Recorder::Verdict;

TEST(recorder_waits_for_a_frame_boundary_before_appending) {
  Recorder r;
  r.Arm(1);
  CHECK(r.waiting_for_boundary());
  // Commands from the middle of the frame in progress are not recorded.
  CHECK(r.OnCommand(Kind::Draw) == Verdict::Idle);
  CHECK(r.OnCommand(Kind::Resolve) == Verdict::Idle);
  CHECK(r.waiting_for_boundary());
  // The Present that ends that frame is the boundary, and is not itself part of the new frame.
  CHECK(r.OnCommand(Kind::Present) == Verdict::Idle);
  CHECK(!r.waiting_for_boundary());
  // The next command starts the new frame.
  CHECK(r.OnCommand(Kind::Draw) == Verdict::StartAppend);
  CHECK(r.OnCommand(Kind::Draw) == Verdict::Append);
  CHECK(r.OnCommand(Kind::Present) == Verdict::AppendClose);
  CHECK_EQ(r.remaining(), 0);
  // Disarmed afterwards: nothing else is recorded until the next arm.
  CHECK(r.OnCommand(Kind::Draw) == Verdict::Idle);
}

TEST(recorder_records_the_requested_number_of_frames) {
  Recorder r;
  r.Arm(2);
  CHECK(r.OnCommand(Kind::Present) == Verdict::Idle);  // boundary
  CHECK(r.OnCommand(Kind::Draw) == Verdict::StartAppend);
  CHECK(r.OnCommand(Kind::Present) == Verdict::AppendClose);
  CHECK_EQ(r.remaining(), 1);
  // Frame two starts at the very next command: the closing Present is the boundary.
  CHECK(r.OnCommand(Kind::Draw) == Verdict::StartAppend);
  CHECK(r.OnCommand(Kind::Present) == Verdict::AppendClose);
  CHECK_EQ(r.remaining(), 0);
  CHECK(r.OnCommand(Kind::Draw) == Verdict::Idle);
}

TEST(recorder_arm_zero_and_cancel_record_nothing) {
  Recorder r;
  r.Arm(0);
  CHECK(!r.waiting_for_boundary());
  CHECK(r.OnCommand(Kind::Draw) == Verdict::Idle);
  r.Arm(3);
  r.Cancel();
  CHECK(r.OnCommand(Kind::Present) == Verdict::Idle);
  CHECK(r.OnCommand(Kind::Draw) == Verdict::Idle);
}

TEST(recorder_rearm_starts_a_fresh_wait) {
  Recorder r;
  r.Arm(1);
  CHECK(r.OnCommand(Kind::Present) == Verdict::Idle);
  CHECK(r.OnCommand(Kind::Draw) == Verdict::StartAppend);
  // A second arm while recording must not splice two frames together: it waits for a boundary again.
  r.Arm(1);
  CHECK(r.waiting_for_boundary());
  CHECK(r.OnCommand(Kind::Draw) == Verdict::Idle);
  CHECK(r.OnCommand(Kind::Present) == Verdict::Idle);
  CHECK(r.OnCommand(Kind::Draw) == Verdict::StartAppend);
}

TEST(recorder_a_present_as_the_first_command_is_still_a_whole_frame) {
  // Degenerate but reachable (a frame of one present): it must close rather than wait forever.
  Recorder r;
  r.Arm(1);
  CHECK(r.OnCommand(Kind::Present) == Verdict::Idle);  // boundary
  CHECK(r.OnCommand(Kind::Present) == Verdict::AppendClose);
  CHECK_EQ(r.remaining(), 0);
}
