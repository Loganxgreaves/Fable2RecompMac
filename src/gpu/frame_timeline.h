// Frame timeline: where a frame's wall time actually goes.
//
// Why this exists. The per-frame counters we already print do not reconcile: in the Rookridge inn the wall p50 was
// 20.87 ms while the game thread measured 11.0, the render thread 5.7 and the GPU 15.95. Whatever the missing ~5 ms
// is, it is not visible in any of those averages, because averages hide *when* a thread was blocked. A timeline
// answers the question directly: over one frame, which stretches of wall time were covered by recorded work, and
// which were not.
//
// The rule that makes this trustworthy, and that the tests enforce: an interval is only recorded by the shipping
// code and passed in as ticks, so the summary can be checked by arithmetic alone. Nothing here touches Metal, the
// SDK or plume - it is testable without a GPU, the same way callback_policy.h and resolve_policy.h are.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace timeline {

using i64 = std::int64_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;

// Kinds are coarse on purpose. Recording every draw would make the timeline a profiler's index rather than an
// answer, and the questions being asked are per-stage: who was running, and who was waiting.
enum class Kind : u8 {
  Frame,       // the whole guest frame, game thread
  GuestTick,   // guest code inside the frame (Fable2FrameBegin..FrameEnd)
  Pause,       // the frame limiter's sleep: wall time deliberately spent
  Capture,     // translating a guest draw into a render command, game thread
  RenderExec,  // executing queued render commands, render thread
  Draw,        // one replayed draw on the render thread (nested in RenderExec)
  Present,     // acquire/blit/submit/fence for the drawable
  Wait,        // a blocking wait on the GPU or the render thread
  Writeback,   // the blocking writeback handoff
  Count
};

inline const char *KindName(Kind k) {
  switch (k) {
    case Kind::Frame:      return "frame";
    case Kind::GuestTick:  return "guest";
    case Kind::Pause:      return "pause";
    case Kind::Capture:    return "capture";
    case Kind::RenderExec: return "render";
    case Kind::Draw:       return "draw";
    case Kind::Present:    return "present";
    case Kind::Wait:       return "wait";
    case Kind::Writeback:  return "writeback";
    default:               return "?";
  }
}

struct Interval {
  Kind kind = Kind::Frame;
  u32 thread = 0;
  u32 parent = 0;
  i64 begin = 0;
  i64 end = 0;
  bool closed = false;
};

constexpr u32 kNone = 0xffffffffu;
constexpr u32 kMaxThreads = 8;

// A fixed-capacity recorder: no allocation while recording, because allocating inside a frame being measured would
// change the measurement. Overflow is counted rather than silently dropped - a timeline that quietly loses events
// is worse than one that says it did.
struct Recorder {
  static constexpr u32 kCapacity = 4096;

  Interval items[kCapacity]{};
  u32 count = 0;
  u32 dropped = 0;
  u32 open[kMaxThreads]{};  // innermost open interval per thread
  i64 frame_begin = 0;
  i64 frame_end = 0;
  bool frame_open = false;
  bool frame_closed = false;

  void Reset() {
    count = 0;
    dropped = 0;
    frame_begin = 0;
    frame_end = 0;
    frame_open = false;
    frame_closed = false;
    for (u32 &o : open)
      o = kNone;
  }

  // Opens the frame itself. Any interval still open from the previous frame is closed here: a leaked scope must not
  // corrupt this frame's accounting (and must not go on masking a real gap).
  void BeginFrame(i64 tick) {
    Reset();
    frame_open = true;
    frame_begin = tick;
    const u32 i = Push(Kind::Frame, 0, kNone, tick);
    open[0] = i;
  }

  void EndFrame(i64 tick) {
    if (!frame_open)
      return;
    for (u32 t = 0; t < kMaxThreads; ++t)
      while (open[t] != kNone)
        Close(open[t], tick);
    frame_end = tick;
    frame_open = false;
    frame_closed = true;
  }

  u32 Push(Kind kind, u32 thread, u32 parent, i64 tick) {
    if (count >= kCapacity) {
      ++dropped;
      return kNone;
    }
    if (thread >= kMaxThreads)
      thread = 0;
    Interval &it = items[count];
    it.kind = kind;
    it.thread = thread;
    it.parent = parent == kNone ? open[thread] : parent;
    it.begin = tick;
    it.end = tick;
    it.closed = false;
    const u32 index = count++;
    open[thread] = index;
    return index;
  }

  // Opens a nested interval under whatever that thread currently has open.
  u32 Open(Kind kind, u32 thread, i64 tick) { return Push(kind, thread, kNone, tick); }

  u32 ParentOf(u32 thread) const { return thread < kMaxThreads ? open[thread] : kNone; }

  void Close(u32 index, i64 tick) {
    if (index == kNone || index >= count)
      return;
    Interval &it = items[index];
    if (it.closed)
      return;
    it.end = tick < it.begin ? it.begin : tick;
    it.closed = true;
    // Re-open the parent as the thread's innermost, walking up in case scopes closed out of order.
    u32 t = it.thread < kMaxThreads ? it.thread : 0;
    u32 p = it.parent;
    while (p != kNone && p < count && items[p].closed)
      p = items[p].parent;
    open[t] = p;
  }
};

// RAII scope for the shipping code: one line at a call site, and it closes on every exit path.
struct Scope {
  Recorder *rec = nullptr;
  u32 index = kNone;

  Scope() = default;
  Scope(Recorder &r, Kind kind, u32 thread, i64 tick) : rec(&r), index(r.Open(kind, thread, tick)) {}
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;
  Scope(Scope &&other) noexcept : rec(other.rec), index(other.index) { other.rec = nullptr; other.index = kNone; }
  ~Scope() {
    // The tick is supplied by the caller on destruction because closing needs "now"; the caller passes it through
    // End() so a single clock read covers the whole scope.
    if (rec && index != kNone && !rec->items[index].closed)
      rec->Close(index, rec->items[index].begin);
  }
  void End(i64 tick) {
    if (rec && index != kNone) {
      rec->Close(index, tick);
      rec = nullptr;
      index = kNone;
    }
  }
};

struct StageTotal {
  Kind kind = Kind::Frame;
  i64 inclusive = 0;  // summed across threads and intervals
  i64 exclusive = 0;  // inclusive minus children
  u32 count = 0;      // how many intervals of this kind
};

struct Span {
  i64 begin = 0;
  i64 end = 0;
  i64 Length() const { return end - begin; }
};

struct Summary {
  i64 frame = 0;        // frame_end - frame_begin
  i64 covered = 0;      // union of every non-Frame interval
  i64 unexplained = 0;  // frame - covered, never negative
  i64 paused = 0;       // of which: the frame limiter's sleep, time deliberately not spent
  i64 idle = 0;         // unexplained excluding the pause: the number worth chasing
  i64 covered_game = 0; // union restricted to thread 0 (the game thread)
  i64 covered_render = 0;
  std::vector<StageTotal> stages;
  std::vector<Span> gaps;  // uncovered stretches, longest first
  u32 dropped = 0;
  bool valid = false;
};

// Merges intervals on one thread (or all) into disjoint spans and returns their union length. Intervals outside the
// frame are clipped: a timeline must not report more time than the frame had.
inline std::vector<Span> MergeCoverage(const Recorder &r, u32 thread, bool any_thread) {
  std::vector<Span> spans;
  for (u32 i = 0; i < r.count; ++i) {
    const Interval &it = r.items[i];
    if (it.kind == Kind::Frame || it.kind == Kind::Pause)
      continue;  // the frame contains everything; a sleep is time not spent, not coverage
    if (!any_thread && it.thread != thread)
      continue;
    i64 b = it.begin, e = it.end;
    if (b < r.frame_begin)
      b = r.frame_begin;
    if (e > r.frame_end)
      e = r.frame_end;
    if (e > b)
      spans.push_back({b, e});
  }
  std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) { return a.begin < b.begin; });
  std::vector<Span> merged;
  for (const Span &s : spans) {
    if (!merged.empty() && s.begin <= merged.back().end) {
      merged.back().end = std::max(merged.back().end, s.end);
    } else {
      merged.push_back(s);
    }
  }
  return merged;
}

inline i64 CoverageLength(const std::vector<Span> &spans) {
  i64 total = 0;
  for (const Span &s : spans)
    total += s.Length();
  return total;
}

// Gaps: stretches of the frame with no recorded work at all. These are the answer to "where did the time go",
// so they are sorted longest first.
inline std::vector<Span> Gaps(const Recorder &r, const std::vector<Span> &covered, i64 min_length) {
  std::vector<Span> gaps;
  i64 cursor = r.frame_begin;
  // A zero-length hole is not a hole. Without the explicit > 0 test, min_length 0 emitted one at the frame's start
  // and another at its end for any fully covered frame, which reads as "time went missing" when none did.
  auto add = [&](i64 begin, i64 end) {
    const i64 len = end - begin;
    if (len > 0 && len >= min_length)
      gaps.push_back({begin, end});
  };
  for (const Span &s : covered) {
    add(cursor, s.begin);
    cursor = std::max(cursor, s.end);
  }
  add(cursor, r.frame_end);
  std::sort(gaps.begin(), gaps.end(), [](const Span &a, const Span &b) { return a.Length() > b.Length(); });
  return gaps;
}

// Union length of one kind only. Used for the pause so it can be named instead of being reported as unexplained:
// a capped 60 fps frame spends most of its wall time asleep, and calling that "unexplained 10.16 ms" sent the first
// reading of this instrument after the wrong thing.
inline i64 CoverageOfKind(const Recorder &r, Kind kind) {
  std::vector<Span> spans;
  for (u32 i = 0; i < r.count; ++i) {
    const Interval &it = r.items[i];
    if (it.kind != kind || !it.closed || it.end < it.begin)
      continue;
    const i64 b = std::max(it.begin, r.frame_begin);
    const i64 e = std::min(it.end, r.frame_end);
    if (e > b)
      spans.push_back({b, e});
  }
  std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) { return a.begin < b.begin; });
  i64 total = 0, cursor = 0;
  bool any = false;
  for (const Span &s : spans) {
    if (!any || s.begin > cursor) {
      total += s.Length();
      cursor = s.end;
      any = true;
    } else if (s.end > cursor) {
      total += s.end - cursor;
      cursor = s.end;
    }
  }
  return total;
}

inline Summary Summarise(const Recorder &r, i64 min_gap = 0) {
  Summary sum;
  sum.dropped = r.dropped;
  sum.valid = r.frame_closed && r.frame_end >= r.frame_begin;
  sum.frame = sum.valid ? r.frame_end - r.frame_begin : 0;

  sum.stages.reserve(static_cast<size_t>(Kind::Count));
  for (u8 k = 0; k < static_cast<u8>(Kind::Count); ++k) {
    StageTotal st;
    st.kind = static_cast<Kind>(k);
    for (u32 i = 0; i < r.count; ++i) {
      const Interval &it = r.items[i];
      if (it.kind != st.kind || !it.closed || it.end < it.begin)
        continue;
      st.inclusive += it.end - it.begin;
      ++st.count;
    }
    sum.stages.push_back(st);
  }
  // Exclusive: subtract the children's inclusive spans from each interval. Children are only those opened directly
  // under it, so nested waits are attributed once.
  for (u32 i = 0; i < r.count; ++i) {
    const Interval &it = r.items[i];
    if (!it.closed || it.end < it.begin)
      continue;
    i64 exclusive = it.end - it.begin;
    for (u32 j = 0; j < r.count; ++j) {
      const Interval &child = r.items[j];
      if (child.parent != i || !child.closed || j == i || child.end < child.begin)
        continue;
      exclusive -= child.end - child.begin;
    }
    if (exclusive < 0)
      exclusive = 0;
    sum.stages[static_cast<size_t>(it.kind)].exclusive += exclusive;
  }

  const std::vector<Span> all = MergeCoverage(r, 0, true);
  sum.covered = CoverageLength(all);
  sum.covered_game = CoverageLength(MergeCoverage(r, 0, false));
  sum.covered_render = CoverageLength(MergeCoverage(r, 1, false));
  sum.unexplained = sum.frame - sum.covered;
  if (sum.unexplained < 0)
    sum.unexplained = 0;
  sum.paused = CoverageOfKind(r, Kind::Pause);
  sum.idle = sum.unexplained - sum.paused;
  if (sum.idle < 0)
    sum.idle = 0;
  sum.gaps = Gaps(r, all, min_gap);
  return sum;
}

// Chrome trace (chrome://tracing, Perfetto). Ticks are nanoseconds relative to the frame's begin, so a trace from a
// debug log can be read without knowing the process's clock origin.
inline std::string ToJson(const Recorder &r, const Summary &sum) {
  std::string out;
  out.reserve(1 + r.count * 96 + 64);
  out += "{\"traceEvents\":[";
  char buf[256];
  out += "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":0,\"args\":{\"name\":\"game\"}},";
  out += "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"render\"}},";
  for (u32 i = 0; i < r.count; ++i) {
    const Interval &it = r.items[i];
    if (!it.closed)
      continue;
    const i64 b = it.begin - r.frame_begin;
    const i64 d = std::max<i64>(0, it.end - it.begin);
    std::snprintf(buf, sizeof(buf),
                  "{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\",\"ts\":%lld,\"dur\":%lld,\"pid\":1,\"tid\":%u,"
                  "\"args\":{\"parent\":%u}},",
                  KindName(it.kind), it.parent == kNone ? "stage" : "nested", static_cast<long long>(b),
                  static_cast<long long>(d), it.thread, it.parent);
    out += buf;
  }
  if (!out.empty() && out.back() == ',')
    out.pop_back();
  std::snprintf(buf, sizeof(buf),
                "],\"displayTimeUnit\":\"ns\",\"frame\":%lld,\"covered\":%lld,\"paused\":%lld,"
                "\"unexplained\":%lld,\"idle\":%lld}",
                static_cast<long long>(sum.frame), static_cast<long long>(sum.covered),
                static_cast<long long>(sum.paused), static_cast<long long>(sum.unexplained),
                static_cast<long long>(sum.idle));
  out += buf;
  return out;
}

}  // namespace timeline
