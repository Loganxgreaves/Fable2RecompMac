// R4: timeline instrumentation for the real renderer.
#include "gpu/fable2_timeline.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

#include "core/logging.h"
#include "gpu/frame_timeline.h"

namespace fable2::tl {

namespace {
timeline::Recorder g_rec;
std::atomic<bool> g_recording{false};
std::atomic<bool> g_draws{false};
std::atomic<int> g_frames_left{0};
std::atomic<int> g_frames_total{0};
i64 g_min_gap_ns = 200000;
u32 g_guest = timeline::kNone;
u32 g_pause = timeline::kNone;

// The render thread claims slot 1; the thread that opens the frame is the game thread (slot 0).
thread_local u32 t_thread = 0;
thread_local bool t_claimed = false;

REXCVAR_DEFINE_INT32(fable2_timeline, 0, "Fable2",
                     "Diagnostic: record N frames of the frame timeline, then write logs/timeline.json");
REXCVAR_DEFINE_INT32(fable2_timeline_gap_us, 200, "Fable2", "Diagnostic: timeline gaps shorter than this are ignored");
REXCVAR_DEFINE_BOOL(fable2_timeline_draws, false, "Fable2",
                    "Diagnostic: timeline also records per-draw capture (overflows the 4096-slot recorder in busy scenes)");
}  // namespace

i64 NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool Active() { return g_draws.load(std::memory_order_relaxed) || g_recording.load(std::memory_order_relaxed); }
bool RecordingDraws() { return g_draws.load(std::memory_order_relaxed); }

u32 ThreadIndex() { return t_thread; }
void ClaimThread(u32 index) {
  t_thread = index;
  t_claimed = true;
}

void PollCvars() {
  const int want = REXCVAR_GET(fable2_timeline);
  const bool draws = REXCVAR_GET(fable2_timeline_draws);
  g_draws.store(draws, std::memory_order_relaxed);
  g_min_gap_ns = i64(REXCVAR_GET(fable2_timeline_gap_us)) * 1000;
  if (want > 0 && g_frames_left.load(std::memory_order_relaxed) == 0 &&
      !g_recording.load(std::memory_order_relaxed)) {
    g_frames_total.store(want, std::memory_order_relaxed);
    g_frames_left.store(want, std::memory_order_relaxed);
    g_recording.store(true, std::memory_order_relaxed);
    EOT_INFO("[timeline] recording {} frames", want);
    // One-shot: clear the request so the dump is not retriggered, and so a leftover cvar cannot cost frames later.
    REXCVAR_SET(fable2_timeline, 0);
  }
}

void Dump() {
  const timeline::Summary sum = timeline::Summarise(g_rec, g_min_gap_ns);
  std::error_code ec;
  std::filesystem::create_directories("logs", ec);
  const std::string json = timeline::ToJson(g_rec, sum);
  if (std::FILE *f = std::fopen("logs/timeline.json", "wb")) {
    std::fwrite(json.data(), 1, json.size(), f);
    std::fclose(f);
  }
  const double ms = 1.0 / 1e6;
  EOT_INFO("[timeline] frame {:.2f} ms: covered {:.2f} (game {:.2f}, render {:.2f}), pause {:.2f}, "
           "idle {:.2f}, dropped {}",
           double(sum.frame) * ms, double(sum.covered) * ms, double(sum.covered_game) * ms,
           double(sum.covered_render) * ms, double(sum.paused) * ms, double(sum.idle) * ms, sum.dropped);
  for (const timeline::StageTotal &st : sum.stages) {
    if (st.kind == timeline::Kind::Frame || st.count == 0)
      continue;
    EOT_INFO("[timeline]   {:<9} incl {:7.2f} ms  excl {:7.2f} ms  x{}", timeline::KindName(st.kind),
             double(st.inclusive) * ms, double(st.exclusive) * ms, st.count);
  }
  for (size_t i = 0; i < sum.gaps.size() && i < 5; ++i) {
    EOT_INFO("[timeline]   gap {:.2f} ms at {:.2f} ms", double(sum.gaps[i].Length()) * ms,
             double(sum.gaps[i].begin - g_rec.frame_begin) * ms);
  }
  EOT_INFO("[timeline] wrote logs/timeline.json ({} events)", g_rec.count);
  g_recording.store(false, std::memory_order_relaxed);
}

void FrameBegin() {
  if (!t_claimed) {  // the frame's opener is the game thread
    t_thread = 0;
    t_claimed = true;
  }
  PollCvars();
  if (!Active())
    return;
  const i64 now = NowNs();
  // The frame ends where the next one begins, so the limiter's sleep is inside the frame's wall time. A frame
  // measured from guest-begin to guest-end would hide the pause and overstate coverage.
  if (g_rec.frame_open) {
    g_rec.EndFrame(now);
    if (g_recording.load(std::memory_order_relaxed)) {
      Dump();
      g_frames_left.store(0, std::memory_order_relaxed);
      return;
    }
  }
  g_rec.BeginFrame(now);
  g_guest = g_rec.Open(timeline::Kind::GuestTick, 0, now);
}

void FrameEnd() {
  if (g_guest != timeline::kNone) {
    g_rec.Close(g_guest, NowNs());
    g_guest = timeline::kNone;
  }
}

void PauseBegin() {
  if (!Active() || !g_rec.frame_open)
    return;
  g_pause = g_rec.Open(timeline::Kind::Pause, 0, NowNs());
}

void PauseEnd() {
  if (g_pause != timeline::kNone) {
    g_rec.Close(g_pause, NowNs());
    g_pause = timeline::kNone;
  }
}

Scope::Scope(timeline::Kind kind) {
  if (!Active() || !g_rec.frame_open)
    return;
  rec = &g_rec;
  index = g_rec.Open(kind, t_thread, NowNs());
}

void Scope::End() {
  if (rec && index != timeline::kNone) {
    rec->Close(index, NowNs());
    rec = nullptr;
    index = timeline::kNone;
  }
}

Scope::~Scope() { End(); }

}  // namespace fable2::tl
