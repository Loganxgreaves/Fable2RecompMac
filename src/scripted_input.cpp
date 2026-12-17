// Fable 2: scripted controller input for unattended tests (tools/smoke_test.py).
//
// The keyboard-as-controller driver only sees keys while the game window has
// focus, so tests that send key presses take over the user's desktop. Instead,
// a test writes a script to "input_now" next to the executable; the game reads
// it (and deletes it) on its next XamInputGetState call and plays it back as
// pad 0, whatever window is in front.
//
// Script: whitespace-separated items NAME:holdMs[:pauseMs] (pause defaults to
// 150 ms), played one after another; a new script starts when the current one
// ends. NAME is a button (A B X Y START BACK LB RB LT RT LS RS DUP DDOWN DLEFT
// DRIGHT), a full stick deflection (LX+ LX- LY+ LY- RX+ RX- RY+ RY-), several of
// those held together joined by '&' (LY+&RX+), WAIT, or
// DISCONNECT (pad 0 reports not connected, as when the window loses focus
// with the keyboard driver).
//
// Once a script has been received, pad 0 always reports connected (with the
// real input merged in), so the game never pauses for a lost controller while
// its window is in the background.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <rex/filesystem.h>
#include <rex/hook.h>
#include <rex/input/input.h>
#include <rex/input/input_system.h>
#include <rex/runtime.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>
#include <rex/system/xtypes.h>

#include "core/logging.h"

using rex::X_RESULT;

namespace {

using Clock = std::chrono::steady_clock;

struct Segment {
  int64_t startMs = 0, endMs = 0;
  uint16_t buttons = 0;
  uint8_t lt = 0, rt = 0;
  int16_t axis[4] = {};  // lx, ly, rx, ry
  bool disconnect = false;
};

struct Player {
  std::mutex mutex;
  bool armed = false;
  Clock::time_point epoch = Clock::now();
  Clock::time_point lastPoll{};
  int64_t endMs = 0;
  std::vector<Segment> segments;
  uint32_t changes = 0;
  uint64_t lastKey = 0;
};

Player &player() {
  static Player p;
  return p;
}

// Snapshot of the pad state actually delivered to the guest, read by gameplay_trace.h's pump
// thread. Updated on every XamInputGetState call so the trace records the merged input (real pad
// + scripted overlay), not the script text.
struct TracePad {
  std::atomic<uint16_t> buttons{0};
  std::atomic<int16_t> lx{0}, ly{0}, rx{0}, ry{0};
  std::atomic<uint8_t> lt{0}, rt{0}, connected{0}, scripted{0};
};
TracePad &trace_pad() {
  static TracePad p;
  return p;
}

void UpdateTracePad(const rex::input::X_INPUT_STATE *state, bool connected, bool scripted) {
  TracePad &t = trace_pad();
  if (state != nullptr) {
    const auto &g = state->gamepad;
    t.buttons.store(static_cast<uint16_t>(g.buttons), std::memory_order_relaxed);
    t.lx.store(static_cast<int16_t>(g.thumb_lx), std::memory_order_relaxed);
    t.ly.store(static_cast<int16_t>(g.thumb_ly), std::memory_order_relaxed);
    t.rx.store(static_cast<int16_t>(g.thumb_rx), std::memory_order_relaxed);
    t.ry.store(static_cast<int16_t>(g.thumb_ry), std::memory_order_relaxed);
    t.lt.store(static_cast<uint8_t>(g.left_trigger), std::memory_order_relaxed);
    t.rt.store(static_cast<uint8_t>(g.right_trigger), std::memory_order_relaxed);
  }
  t.connected.store(connected ? 1 : 0, std::memory_order_relaxed);
  t.scripted.store(scripted ? 1 : 0, std::memory_order_relaxed);
}

}  // namespace

extern "C" void Fable2TracePadState(uint16_t *buttons, int16_t axes[4], uint8_t *lt, uint8_t *rt,
                                    uint8_t *connected, uint8_t *scripted) {
  TracePad &t = trace_pad();
  if (buttons != nullptr) *buttons = t.buttons.load(std::memory_order_relaxed);
  if (axes != nullptr) {
    axes[0] = t.lx.load(std::memory_order_relaxed);
    axes[1] = t.ly.load(std::memory_order_relaxed);
    axes[2] = t.rx.load(std::memory_order_relaxed);
    axes[3] = t.ry.load(std::memory_order_relaxed);
  }
  if (lt != nullptr) *lt = t.lt.load(std::memory_order_relaxed);
  if (rt != nullptr) *rt = t.rt.load(std::memory_order_relaxed);
  if (connected != nullptr) *connected = t.connected.load(std::memory_order_relaxed);
  if (scripted != nullptr) *scripted = t.scripted.load(std::memory_order_relaxed);
}

namespace {

int64_t NowMs(const Player &p) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - p.epoch).count();
}

// One input name applied to seg (buttons accumulate, a stick sets its axis).
bool ApplyName(const std::string &name, Segment &seg) {
  struct Button {
    const char *name;
    uint16_t bit;
  };
  static const Button kButtons[] = {
      {"DUP", 0x0001}, {"DDOWN", 0x0002}, {"DLEFT", 0x0004}, {"DRIGHT", 0x0008}, {"START", 0x0010},
      {"BACK", 0x0020}, {"LS", 0x0040}, {"RS", 0x0080}, {"LB", 0x0100}, {"RB", 0x0200},
      {"A", 0x1000}, {"B", 0x2000}, {"X", 0x4000}, {"Y", 0x8000},
  };
  for (const Button &b : kButtons) {
    if (name == b.name) {
      seg.buttons |= b.bit;
      return true;
    }
  }
  if (name == "LT" || name == "RT") {
    (name == "LT" ? seg.lt : seg.rt) = 255;
    return true;
  }
  if (name == "WAIT")
    return true;
  if (name == "DISCONNECT") {
    seg.disconnect = true;  // pad 0 reports not connected
    return true;
  }
  if (name.size() == 3 && (name[0] == 'L' || name[0] == 'R') && (name[1] == 'X' || name[1] == 'Y') &&
      (name[2] == '+' || name[2] == '-')) {
    const int index = (name[0] == 'R' ? 2 : 0) + (name[1] == 'Y' ? 1 : 0);
    seg.axis[index] = name[2] == '+' ? 32767 : -32768;
    return true;
  }
  return false;
}

// NAME may combine inputs held together with '&' (LY+&RX+: walk while turning).
bool ParseItem(const std::string &item, Segment &seg, int64_t &hold, int64_t &pause) {
  const size_t c1 = item.find(':');
  if (c1 == std::string::npos)
    return false;
  const std::string name = item.substr(0, c1);
  const size_t c2 = item.find(':', c1 + 1);
  hold = std::stoll(item.substr(c1 + 1, c2 == std::string::npos ? std::string::npos : c2 - c1 - 1));
  pause = c2 == std::string::npos ? 150 : std::stoll(item.substr(c2 + 1));
  size_t start = 0;
  while (start <= name.size()) {
    const size_t amp = name.find('&', start);
    const std::string part = name.substr(start, amp == std::string::npos ? std::string::npos : amp - start);
    if (part.empty() || !ApplyName(part, seg))
      return false;
    if (amp == std::string::npos)
      break;
    start = amp + 1;
  }
  return true;
}

void PollScriptLocked(Player &p) {
  const auto now = Clock::now();
  if (now - p.lastPoll < std::chrono::milliseconds(50))
    return;
  p.lastPoll = now;
  std::error_code ec;
  const auto path = rex::filesystem::GetExecutableFolder() / "input_now";
  if (!std::filesystem::exists(path, ec))
    return;
  std::string text;
  {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
  }
  std::filesystem::remove(path, ec);
  const int64_t t = NowMs(p);
  int64_t at = std::max(t, p.endMs);
  std::istringstream items(text);
  std::string item;
  uint32_t count = 0;
  while (items >> item) {
    Segment seg;
    int64_t hold = 0, pause = 0;
    try {
      if (!ParseItem(item, seg, hold, pause)) {
        EOT_WARN("[input] unknown script item '{}'", item);
        continue;
      }
    } catch (...) {
      EOT_WARN("[input] bad script item '{}'", item);
      continue;
    }
    seg.startMs = at;
    seg.endMs = at + hold;
    p.segments.push_back(seg);
    at = seg.endMs + pause;
    ++count;
  }
  p.endMs = at;
  p.armed = true;
  EOT_INFO("[input] script: {} items, {} ms", count, at - t);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Recording: a human plays the menus once with a controller, and what they pressed comes back out as
// a script this file's own parser can replay (`input_now`).
//
// WHY: this build has no keyboard bindings at all (the SDK we link carries no MnkInputDriver), so the
// only way to automate the front end is pad input — and the front end's order is not something to
// guess at. Guessing ended two trials in "Title terminated; hard-exiting process": a wrong button on
// the title menu selects Quit.
//
// Enabled by FABLE2_INPUT_RECORD=1 (writes input_record.txt beside the executable) or by giving it a
// path. Runs are emitted as NAME:durMs tokens, `&`-joined, WAIT for quiet, exactly as PollScriptLocked
// reads them.
namespace {

struct PadRecorder {
  bool wanted = false;
  std::FILE *out = nullptr;
  uint16_t last_buttons = 0;
  int16_t last_lx = 0, last_ly = 0, last_rx = 0, last_ry = 0;
  int64_t run_started = 0;
  bool started = false;
  std::mutex mutex;
};

PadRecorder &recorder() {
  static PadRecorder r;
  return r;
}

const char *StickName(int16_t lx, int16_t ly, int16_t rx, int16_t ry, char *buf, size_t len) {
  // The vocabulary holds full deflections only, which is what a menu needs and what the parser plays.
  // A QUARTER OF FULL, not half. The script vocabulary only has full deflections, so a gentle push
  // that never crossed 16384 was recorded as nothing at all and replayed as nothing at all — the
  // replay would sit still while the recording showed the player moving. Anything past a quarter is
  // something the player meant, and the parser plays it as the full push it stands for.
  constexpr int16_t kDeflect = 8192;
  buf[0] = 0;
  const struct {
    int16_t v;
    const char *name;
  } axes[] = {{ly, "LY+"}, {ly, "LY-"}, {lx, "LX+"}, {lx, "LX-"}, {rx, "RX+"}, {rx, "RX-"}, {ry, "RY+"}, {ry, "RY-"}};
  (void)axes;
  if (ly <= -kDeflect) std::strncat(buf, "&LY+", len - std::strlen(buf) - 1);
  if (ly >= kDeflect) std::strncat(buf, "&LY-", len - std::strlen(buf) - 1);
  if (lx <= -kDeflect) std::strncat(buf, "&LX+", len - std::strlen(buf) - 1);
  if (lx >= kDeflect) std::strncat(buf, "&LX-", len - std::strlen(buf) - 1);
  if (ry <= -kDeflect) std::strncat(buf, "&RY+", len - std::strlen(buf) - 1);
  if (ry >= kDeflect) std::strncat(buf, "&RY-", len - std::strlen(buf) - 1);
  if (rx <= -kDeflect) std::strncat(buf, "&RX+", len - std::strlen(buf) - 1);
  if (rx >= kDeflect) std::strncat(buf, "&RX-", len - std::strlen(buf) - 1);
  return buf;
}

void EmitRunLocked(PadRecorder &r, uint16_t buttons, int16_t lx, int16_t ly, int16_t rx, int16_t ry, int64_t now) {
  if (!r.out || !r.started) return;
  const int64_t dur = now - r.run_started;
  if (dur <= 0) return;
  char names[128] = {0};
  char stick[64];
  static const struct {
    uint16_t bit;
    const char *name;
  } kButtons[] = {{0x0001, "DUP"}, {0x0002, "DDOWN"}, {0x0004, "DLEFT"}, {0x0008, "DRIGHT"},
                  {0x0010, "START"}, {0x0020, "BACK"}, {0x0040, "LS"}, {0x0080, "RS"},
                  {0x0100, "LB"}, {0x0200, "RB"}, {0x1000, "A"}, {0x2000, "B"},
                  {0x4000, "X"}, {0x8000, "Y"}};
  for (const auto &b : kButtons) {
    if ((buttons & b.bit) == 0) continue;
    if (names[0]) std::strncat(names, "&", sizeof(names) - std::strlen(names) - 1);
    std::strncat(names, b.name, sizeof(names) - std::strlen(names) - 1);
  }
  const char *stick_names = StickName(lx, ly, rx, ry, stick, sizeof(stick));
  if (names[0] == 0 && stick_names[0] == 0) {
    std::fprintf(r.out, "WAIT:%lld ", static_cast<long long>(dur));
  } else {
    std::fprintf(r.out, "%s%s:%lld ", names, stick_names, static_cast<long long>(dur));
  }
  std::fflush(r.out);
}

/// Records the state the pad actually reported this poll, emitting the previous run when it changes.
void RecordPoll(const rex::input::X_INPUT_STATE *state) {
  PadRecorder &r = recorder();
  if (!r.wanted || state == nullptr) return;
  const uint16_t buttons = static_cast<uint16_t>(state->gamepad.buttons);
  const int16_t lx = static_cast<int16_t>(state->gamepad.thumb_lx);
  const int16_t ly = static_cast<int16_t>(state->gamepad.thumb_ly);
  const int16_t rx = static_cast<int16_t>(state->gamepad.thumb_rx);
  const int16_t ry = static_cast<int16_t>(state->gamepad.thumb_ry);
  std::lock_guard lock(r.mutex);
  if (!r.out) {
    const char *want = std::getenv("FABLE2_INPUT_RECORD");
    const std::string path = (want != nullptr && *want != 0 && std::strcmp(want, "1") != 0)
                                 ? std::string(want)
                                 : (rex::filesystem::GetExecutableFolder() / "input_record.txt").string();
    r.out = std::fopen(path.c_str(), "w");
    if (r.out == nullptr) {
      r.wanted = false;
      return;
    }
    std::fprintf(r.out, "# replay: paste this file into input_now\n");
  }
  const int64_t now = NowMs(player());
  if (!r.started) {
    r.started = true;
    r.run_started = now;
    r.last_buttons = buttons;
    r.last_lx = lx; r.last_ly = ly; r.last_rx = rx; r.last_ry = ry;
    return;
  }
  if (buttons != r.last_buttons || lx != r.last_lx || ly != r.last_ly || rx != r.last_rx || ry != r.last_ry) {
    EmitRunLocked(r, r.last_buttons, r.last_lx, r.last_ly, r.last_rx, r.last_ry, now);
    r.run_started = now;
    r.last_buttons = buttons;
    r.last_lx = lx; r.last_ly = ly; r.last_rx = rx; r.last_ry = ry;
  }
}

void StartRecorderIfWanted() {
  PadRecorder &r = recorder();
  const char *want = std::getenv("FABLE2_INPUT_RECORD");
  r.wanted = want != nullptr && *want != 0;
}

}  // namespace

extern "C" REX_FUNC(__imp__XamInputGetState) {
  const uint32_t user_index = ctx.r3.u32;
  const uint32_t flags = ctx.r4.u32;
  const uint32_t state_va = ctx.r5.u32;
  (void)user_index;
  constexpr uint32_t kFlagGamepad = 0x01;
  if ((flags & 0xFF) && (flags & kFlagGamepad) == 0) {
    ctx.r3.u64 = X_ERROR_DEVICE_NOT_CONNECTED;
    return;
  }
  (void)base;
  auto *state = state_va ? REX_KERNEL_MEMORY()->TranslateVirtual<rex::input::X_INPUT_STATE *>(state_va) : nullptr;
  auto *is = static_cast<rex::input::InputSystem *>(REX_KERNEL_STATE()->emulator()->input_system());
  // Pad 0 only, as the SDK pins every user to 0.
  X_RESULT result = is ? is->GetState(0, state) : X_ERROR_DEVICE_NOT_CONNECTED;
  StartRecorderIfWanted();
  RecordPoll(state);

  Player &p = player();
  std::lock_guard lock(p.mutex);
  PollScriptLocked(p);
  if (!p.armed) {
    UpdateTracePad(state, result == X_ERROR_SUCCESS, false);
    ctx.r3.u64 = result;
    return;
  }
  const int64_t t = NowMs(p);
  while (!p.segments.empty() && p.segments.front().endMs <= t)
    p.segments.erase(p.segments.begin());
  Segment cur;
  for (const Segment &s : p.segments) {
    if (s.startMs > t)
      break;
    cur = s;
  }
  if (cur.disconnect) {
    UpdateTracePad(nullptr, false, true);
    ctx.r3.u64 = X_ERROR_DEVICE_NOT_CONNECTED;
    return;
  }
  if (state) {
    if (result != X_ERROR_SUCCESS)
      std::memset(static_cast<void *>(state), 0, sizeof(*state));
    auto &g = state->gamepad;
    g.buttons = static_cast<uint16_t>(static_cast<uint16_t>(g.buttons) | cur.buttons);
    g.left_trigger = std::max(g.left_trigger, cur.lt);
    g.right_trigger = std::max(g.right_trigger, cur.rt);
    if (cur.axis[0]) g.thumb_lx = cur.axis[0];
    if (cur.axis[1]) g.thumb_ly = cur.axis[1];
    if (cur.axis[2]) g.thumb_rx = cur.axis[2];
    if (cur.axis[3]) g.thumb_ry = cur.axis[3];
    const uint64_t key = (uint64_t(cur.buttons) << 48) ^ (uint64_t(uint16_t(cur.axis[0])) << 32) ^
                         (uint64_t(uint16_t(cur.axis[1])) << 16) ^ uint16_t(cur.axis[2]) ^
                         (uint64_t(uint16_t(cur.axis[3])) << 8) ^ (uint64_t(cur.lt) << 40) ^ (uint64_t(cur.rt) << 24);
    if (key != p.lastKey) {
      p.lastKey = key;
      ++p.changes;
    }
    state->packet_number = static_cast<uint32_t>(state->packet_number) + (p.changes << 16);
  }
  UpdateTracePad(state, true, true);
  ctx.r3.u64 = X_ERROR_SUCCESS;
}
