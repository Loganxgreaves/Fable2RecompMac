// Fable 2: gameplay oracle trace recorder (Phase 0 of docs/GAMEPLAY-IMPLEMENTATION-PLAN.md).
//
// A host-side pump thread samples guest state by PURE MEMORY READS once per guest sim tick, the
// same architectural precedent RTA uses for its tick pump. It never calls a guest function and never
// touches Gameface's separate Lua state. Enable with FABLE2_GAMEPLAY_TRACE=<path.jsonl>.
//
// The schema is docs/GAMEPLAY-SCHEMA.md (v0). Coordinates are converted from guest world (Z-up,
// unmirrored) to the port's engine/bake world (Y-up, X mirrored) as
// (x, y, z)_guest -> (-x, z, y)_engine.

#pragma once

#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>

extern "C" void Fable2TracePadState(uint16_t *buttons, int16_t axes[4], uint8_t *lt, uint8_t *rt,
                                    uint8_t *connected, uint8_t *scripted);

namespace gameplay_trace {

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct StateSample {
  bool valid = false;
  uint32_t world_tick = 0;
  uint32_t game_tick = 0;
  float world_time = 0.0f;
  Vec3 hero_pos{};
  Vec3 hero_facing{};
  float hero_speed = 0.0f;
  Vec3 cam_pos{}, cam_up{}, cam_fwd{};
  float cam_fov = 0.0f;
  bool cam_valid = false;
  uint16_t buttons = 0;
  int16_t axes[4] = {0, 0, 0, 0};
  uint8_t lt = 0, rt = 0, connected = 0, scripted = 0;
};

namespace detail {

using Clock = std::chrono::steady_clock;

inline uint32_t U32Raw(const uint8_t *base, uint32_t at) {
  if (base == nullptr || at == 0) return 0u;
  return __builtin_bswap32(*reinterpret_cast<const volatile uint32_t *>(base + at));
}

inline float F32Raw(const uint8_t *base, uint32_t at) {
  const uint32_t bits = U32Raw(base, at);
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline uint8_t U8Raw(const uint8_t *base, uint32_t at) {
  if (base == nullptr || at == 0) return 0u;
  return *reinterpret_cast<const volatile uint8_t *>(base + at);
}

inline bool Plausible(uint32_t a) { return a >= 0x10000u && a < 0xC0000000u; }

// The port renders the bake mirrored in X relative to the guest: engine x = -guest x, engine y =
// guest z (up), engine z = guest y (forward). Verified by the save's market pose (+135.85 guest →
// -135.85 engine, floor 39.88 vs guest 39.90 in collision.bin).
inline Vec3 GuestToEngine(float gx, float gy, float gz) { return Vec3{-gx, gz, gy}; }

inline Vec3 Sub(const Vec3 &a, const Vec3 &b) { return Vec3{a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float Dot(const Vec3 &a, const Vec3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 Normalize(const Vec3 &a) {
  const float l = std::sqrt(Dot(a, a));
  if (l < 1e-8f) return Vec3{};
  return Vec3{a.x / l, a.y / l, a.z / l};
}

inline uint32_t GameRoot(const uint8_t *base) {
  return U32Raw(base, 0x83496AB8u);
}

inline uint32_t GameObject(const uint8_t *base) {
  const uint32_t mode = GameRoot(base);
  if (!Plausible(mode)) return 0u;
  const uint32_t game = U32Raw(base, mode + 12u);
  return Plausible(game) ? game : 0u;
}

// Player map entry (`game+0x9C`), sorted stride-12 `{s32 key, u32 record, u32}`.
inline uint32_t PlayerRecord(const uint8_t *base, uint32_t key) {
  const uint32_t game = GameObject(base);
  if (!Plausible(game)) return 0u;
  const uint32_t map = U32Raw(base, game + 0x9Cu);
  if (!Plausible(map)) return 0u;
  const uint32_t begin = U32Raw(base, map + 8u);
  const uint32_t end = U32Raw(base, map + 12u);
  if (!Plausible(begin) || end < begin || end - begin > 12u * 64u) return 0u;
  for (uint32_t at = begin; at + 12u <= end; at += 12u) {
    if (U32Raw(base, at) != key) continue;
    const uint32_t record = U32Raw(base, at + 4u);
    if (Plausible(record)) return record;
  }
  return 0u;
}

// Hero entity candidates: the player map's control block first, then entity-manager player slots
// (root 0x83496B28). A slot can hold either the entity pointer or its handle whose first word is the
// entity, so both are candidates; the caller validates each by reading a finite in-world placement
// (pre-load heap data can otherwise look plausible).
inline uint32_t HeroCandidates(const uint8_t *base, uint32_t out[16]) {
  uint32_t n = 0;
  auto add = [&](uint32_t v) {
    if (!Plausible(v) || n >= 16u) return;
    for (uint32_t i = 0; i < n; ++i) if (out[i] == v) return;
    out[n++] = v;
  };
  for (uint32_t key : {1u, 2u}) {
    const uint32_t record = PlayerRecord(base, key);
    if (!Plausible(record)) continue;
    const uint32_t control = U32Raw(base, record + 16u);
    if (Plausible(control)) add(U32Raw(base, control));
  }
  const uint32_t manager = U32Raw(base, 0x83496B28u);
  if (Plausible(manager)) {
    for (uint32_t slot_off : {0x6Cu, 0x74u, 0x68u, 0x70u}) {
      const uint32_t object = U32Raw(base, manager + slot_off);
      if (!Plausible(object)) continue;
      add(object);
      add(U32Raw(base, object));
    }
  }
  return n;
}

// Read a character's placement: the hybrid character classes (0x82007038 / 0x820071A0 /
// 0x820C4B90) defer position and orientation to the Havok proxy at +0x38 when it is a
// 0x82005720 proxy (phantom +0x2C; basis columns at +0xA0/+0xB0/+0xC0, translation +0xD0), and
// otherwise keep a cached position at +0x70. Direct EC-2 classes state position at +0x20/+0x40.
inline bool InWorld(const Vec3 &p) {
  return p.x > -400.0f && p.x < 400.0f && p.y > -50.0f && p.y < 200.0f && p.z > -100.0f && p.z < 500.0f;
}

inline bool HeroPlacement(const uint8_t *base, uint32_t entity, Vec3 *pos_out, Vec3 *facing_out) {
  if (!Plausible(entity)) return false;
  const uint32_t placement = U32Raw(base, entity + 0x7Cu);
  if (!Plausible(placement)) return false;
  const uint32_t vtable = U32Raw(base, placement);

  auto read_direct = [&](uint16_t pos_off, uint16_t ori_off, bool ori_ok) {
    const float x = F32Raw(base, placement + pos_off);
    const float y = F32Raw(base, placement + pos_off + 4u);
    const float z = F32Raw(base, placement + pos_off + 8u);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;
    *pos_out = GuestToEngine(x, y, z);
    if (!InWorld(*pos_out)) return false;
    if (ori_ok) {
      // Orientation in direct EC-2 layouts is a guest quaternion (x,y,z,w) at ori_off.
      const float qx = F32Raw(base, placement + ori_off);
      const float qy = F32Raw(base, placement + ori_off + 4u);
      const float qz = F32Raw(base, placement + ori_off + 8u);
      const float qw = F32Raw(base, placement + ori_off + 12u);
      const float n = qx * qx + qy * qy + qz * qz + qw * qw;
      if (std::isfinite(n) && n > 1e-6f) {
        // Local +X rotated by the quaternion, projected to horizontal.
        const float fx = 1.0f - 2.0f * (qy * qy + qz * qz);
        const float fy = 2.0f * (qx * qy + qz * qw);
        const float fz = 2.0f * (qx * qz - qy * qw);
        *facing_out = Normalize(Vec3{fx, 0.0f, fy});
        (void)fz;
      }
    }
    return true;
  };

  const bool hybrid = vtable == 0x82007038u || vtable == 0x820071A0u || vtable == 0x820C4B90u;
  if (hybrid) {
    const uint32_t proxy = U32Raw(base, placement + 0x38u);
    if (Plausible(proxy) && U32Raw(base, proxy) == 0x82005720u) {
      const uint32_t phantom = U32Raw(base, proxy + 0x2Cu);
      if (Plausible(phantom)) {
        const float gx = F32Raw(base, phantom + 0xD0u);
        const float gy = F32Raw(base, phantom + 0xD4u);
        const float gz = F32Raw(base, phantom + 0xD8u);
        if (std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz)) {
          *pos_out = GuestToEngine(gx, gy, gz);
          if (!InWorld(*pos_out)) return false;
          // hkTransform basis: three column-major float4 columns; local +X at +0xA0, +Y at +0xB0.
          const float cx = F32Raw(base, phantom + 0xA0u);
          const float cy = F32Raw(base, phantom + 0xA4u);
          Vec3 f = Normalize(Vec3{cx, 0.0f, cy});
          if (Dot(f, f) < 1e-6f) {
            const float bx = F32Raw(base, phantom + 0xB0u);
            const float by = F32Raw(base, phantom + 0xB4u);
            f = Normalize(Vec3{bx, 0.0f, by});
          }
          *facing_out = f;
          return true;
        }
      }
    }
    const float x = F32Raw(base, placement + 0x70u);
    const float y = F32Raw(base, placement + 0x74u);
    const float z = F32Raw(base, placement + 0x78u);
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
      *pos_out = GuestToEngine(x, y, z);
      if (InWorld(*pos_out)) return true;
    }
    return false;
  }
  if (vtable == 0x82007258u || vtable == 0x820E6048u) return read_direct(0x20u, 0x30u, true);
  if (vtable == 0x820CA190u) return read_direct(0x40u, 0x30u, true);
  if (vtable == 0x82006F88u) return read_direct(0x20u, 0x30u, false);
  return false;
}

inline uint32_t CameraManager(const uint8_t *base) {
  const uint32_t record = PlayerRecord(base, 1u);
  if (!Plausible(record)) return 0u;
  const uint32_t view = U32Raw(base, record + 4u);
  if (!Plausible(view)) return 0u;
  const uint32_t manager = U32Raw(base, view + 4u);
  return Plausible(manager) ? manager : 0u;
}

inline bool ReadCameraBlock(const uint8_t *base, uint32_t at, Vec3 *pos, Vec3 *up, Vec3 *fwd,
                            float *fov) {
  uint8_t a[0x38], b[0x38];
  bool coherent = false;
  for (int attempt = 0; attempt < 4 && !coherent; ++attempt) {
    std::memcpy(a, base + at, sizeof(a));
    std::memcpy(b, base + at, sizeof(b));
    coherent = std::memcmp(a, b, sizeof(a)) == 0;
  }
  if (!coherent) return false;
  auto rf = [&a](uint32_t off) {
    uint32_t bits = 0;
    std::memcpy(&bits, a + off, sizeof(bits));
    bits = __builtin_bswap32(bits);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  };
  const float px = rf(0x00u), py = rf(0x04u), pz = rf(0x08u);
  const float ux = rf(0x10u), uy = rf(0x14u), uz = rf(0x18u);
  const float fx = rf(0x20u), fy = rf(0x24u), fz = rf(0x28u);
  const float hfov = rf(0x30u);
  if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) || !std::isfinite(fx) ||
      !std::isfinite(fy) || !std::isfinite(fz) || !std::isfinite(hfov))
    return false;
  const float fl = fx * fx + fy * fy + fz * fz;
  if (fl < 1e-4f) return false;
  *pos = GuestToEngine(px, py, pz);
  *up = Normalize(GuestToEngine(ux, uy, uz));
  *fwd = Normalize(GuestToEngine(fx, fy, fz));
  *fov = hfov;
  return true;
}

inline StateSample Sample(const uint8_t *base) {
  StateSample s;
  if (base == nullptr) return s;
  const uint32_t mode = GameRoot(base);
  if (!Plausible(mode)) return s;
  const uint32_t game = U32Raw(base, mode + 12u);
  if (!Plausible(game)) return s;

  s.world_tick = U32Raw(base, 0x83319650u);
  s.game_tick = U32Raw(base, game + 0xFCu);
  // Game + 0x110 is the sim clock in seconds (double).
  const uint64_t bits = (uint64_t(U32Raw(base, game + 0x110u)) << 32) | U32Raw(base, game + 0x114u);
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(d));
  s.world_time = std::isfinite(d) ? static_cast<float>(d) : 0.0f;

  uint32_t candidates[16];
  const uint32_t ncand = HeroCandidates(base, candidates);
  for (uint32_t ci = 0; ci < ncand; ++ci) {
    const uint32_t hero = candidates[ci];
    Vec3 pos{}, facing{};
    if (!HeroPlacement(base, hero, &pos, &facing)) continue;
    s.hero_pos = pos;
    s.hero_facing = facing;
    s.valid = true;
    break;
  }

  Vec3 cpos{}, cup{}, cfwd{};
  float fov = 0.0f;
  const uint32_t manager = CameraManager(base);
  if (manager != 0u && ReadCameraBlock(base, manager + 0x90u, &cpos, &cup, &cfwd, &fov)) {
    s.cam_pos = cpos;
    s.cam_up = cup;
    s.cam_fwd = cfwd;
    s.cam_fov = fov;
    s.cam_valid = true;
  } else if (ReadCameraBlock(base, 0x8331A230u, &cpos, &cup, &cfwd, &fov)) {
    s.cam_pos = cpos;
    s.cam_up = cup;
    s.cam_fwd = cfwd;
    s.cam_fov = fov;
    s.cam_valid = true;
  }

  uint8_t connected = 0, scripted = 0;
  Fable2TracePadState(&s.buttons, s.axes, &s.lt, &s.rt, &connected, &scripted);
  s.connected = connected;
  s.scripted = scripted;
  return s;
}

inline void AppendFloat(std::string &out, float v) {
  if (!std::isfinite(v)) {
    out += "null";
    return;
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.4f", static_cast<double>(v));
  out += buf;
}

inline void AppendVec(std::string &out, const Vec3 &v) {
  out += '[';
  AppendFloat(out, v.x);
  out += ',';
  AppendFloat(out, v.y);
  out += ',';
  AppendFloat(out, v.z);
  out += ']';
}

inline void WriteHeader(std::FILE *f, const char *path, const StateSample &first) {
  std::time_t now = std::time(nullptr);
  char stamp[32] = {0};
  std::tm tm{};
  gmtime_r(&now, &tm);
  std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", &tm);
  const char *fixture = std::getenv("FABLE2_GAMEPLAY_FIXTURE");
  if (fixture == nullptr || *fixture == 0) fixture = "unlabelled";
  std::string line =
      "{\"type\":\"header\",\"schema\":0,\"source\":\"guest\",\"fixture\":\"";
  for (const char *p = fixture; *p; ++p) {
    if (*p == '"' || *p == '\\') line += '\\';
    line += *p;
  }
  line += "\",\"tick_hz\":15,\"started\":\"";
  line += stamp;
  line += "\",\"build\":\"ReXGlue guest / Metal3\",\"notes\":[\"" ;
  line += path;
  line += "\"]}\n";
  std::fputs(line.c_str(), f);
  std::fflush(f);
}

inline void WriteTick(std::FILE *f, uint32_t rel_tick, const StateSample &s) {
  std::string line = "{\"type\":\"tick\",\"tick\":";
  line += std::to_string(rel_tick);
  line += ",\"t\":";
  AppendFloat(line, static_cast<float>(rel_tick) / 15.0f);
  line += ",\"input\":{\"buttons\":" + std::to_string(s.buttons);
  line += ",\"lx\":"; AppendFloat(line, s.axes[0] / 32767.0f);
  line += ",\"ly\":"; AppendFloat(line, s.axes[1] / 32767.0f);
  line += ",\"rx\":"; AppendFloat(line, s.axes[2] / 32767.0f);
  line += ",\"ry\":"; AppendFloat(line, s.axes[3] / 32767.0f);
  line += ",\"lt\":"; AppendFloat(line, s.lt / 255.0f);
  line += ",\"rt\":"; AppendFloat(line, s.rt / 255.0f);
  line += ",\"connected\":";
  line += s.connected ? "true" : "false";
  line += ",\"scripted\":";
  line += s.scripted ? "true" : "false";
  line += "},\"hero\":{\"pos\":"; AppendVec(line, s.hero_pos);
  line += ",\"facing\":"; AppendVec(line, s.hero_facing);
  line += ",\"yaw\":"; AppendFloat(line, std::atan2(s.hero_facing.x, s.hero_facing.z));
  line += ",\"speed\":";
  AppendFloat(line, s.hero_speed);
  line += ",\"state\":null,\"action\":null}";
  line += ",\"camera\":{\"pos\":"; AppendVec(line, s.cam_pos);
  line += ",\"fwd\":"; AppendVec(line, s.cam_fwd);
  line += ",\"up\":"; AppendVec(line, s.cam_up);
  line += ",\"fov\":"; AppendFloat(line, s.cam_fov);
  line += "},\"world\":{\"time\":"; AppendFloat(line, s.world_time);
  line += ",\"world_tick\":" + std::to_string(s.world_tick);
  line += ",\"game_tick\":" + std::to_string(s.game_tick);
  line += "}}\n";
  std::fputs(line.c_str(), f);
  std::fflush(f);
}

struct Recorder {
  std::atomic<bool> running{false};
  std::thread thread;
  std::FILE *file = nullptr;
  std::string path;
  uint32_t max_ticks = 0;
  uint32_t emitted = 0;

  void Loop() {
    using namespace std::chrono_literals;
    uint32_t last_world = 0;
    uint32_t last_game = 0;
    bool started = false;
    Vec3 prev_pos{};
    Vec3 last_facing{};
    uint32_t prev_tick = 0;
    bool have_prev = false;
    while (running.load(std::memory_order_relaxed)) {
      auto *memory = rex::system::kernel_memory();
      const uint8_t *base = memory != nullptr ? memory->virtual_membase() : nullptr;
      if (base == nullptr) {
        std::this_thread::sleep_for(5ms);
        continue;
      }
      const StateSample s = Sample(base);
      const bool has_hero = s.valid;
      // Wait until the world tick is actually advancing: while the PSO precompile / load transition
      // runs the game tick still advances but the world, hero and camera are frozen, which would
      // emit a garbage baseline. Start the fixture on the first world tick after the frozen one.
      const bool changed = has_hero && s.world_tick != 0 && s.world_tick != last_world;
      if (has_hero && !started && s.world_tick != 0) {
        started = true;
        last_world = s.world_tick;
        last_game = s.game_tick;
        if (file != nullptr) WriteHeader(file, path.c_str(), s);
        continue;
      }
      if (started && changed) {
        last_world = s.world_tick;
        last_game = s.game_tick;
        if (file != nullptr && (max_ticks == 0 || emitted < max_ticks)) {
          StateSample out = s;
          if (have_prev && emitted > prev_tick) {
            const float dt = static_cast<float>(emitted - prev_tick) / 15.0f;
            const float dx = s.hero_pos.x - prev_pos.x;
            const float dz = s.hero_pos.z - prev_pos.z;
            out.hero_speed = dt > 1e-4f ? std::sqrt(dx * dx + dz * dz) / dt : 0.0f;
          }
          prev_pos = s.hero_pos;
          prev_tick = emitted;
          have_prev = true;
          // Facing: the hero's hybrid placement caches position at +0x70 but its orientation proxy
          // vtable is not the 0x82005720 form, so v0 derives facing from the camera basis and the
          // merged pad (the movement controller turns the hero toward that direction), holding the
          // last direction when the stick is centred. Exact while moving forward/strafing; idle
          // facing before the first input uses the camera forward. See docs/GAMEPLAY-SCHEMA.md.
          const float lx = static_cast<float>(s.axes[0]) / 32767.0f;
          const float ly = static_cast<float>(s.axes[1]) / 32767.0f;
          const float mag = std::sqrt(lx * lx + ly * ly);
          const Vec3 cf = Normalize(Vec3{s.cam_fwd.x, 0.0f, s.cam_fwd.z});
          if (s.cam_valid && mag > 0.25f) {
            const Vec3 right{-cf.z, 0.0f, cf.x};
            last_facing = Normalize(Vec3{cf.x * ly + right.x * lx, 0.0f, cf.z * ly + right.z * lx});
          } else if (last_facing.x == 0.0f && last_facing.z == 0.0f && s.cam_valid) {
            last_facing = cf;
          }
          out.hero_facing = last_facing;
          if (out.hero_facing.x == 0.0f && out.hero_facing.z == 0.0f) out.hero_facing = s.hero_facing;
          WriteTick(file, emitted, out);
          ++emitted;
          if (max_ticks != 0 && emitted >= max_ticks) running.store(false);
        }
      }
      std::this_thread::sleep_for(500us);
    }
  }
};

inline Recorder &recorder() {
  static Recorder r;
  return r;
}

}  // namespace detail

inline void Start() {
  const char *want = std::getenv("FABLE2_GAMEPLAY_TRACE");
  if (want == nullptr || *want == 0) return;
  auto &r = detail::recorder();
  if (r.running.load()) return;
  r.path = want;
  r.file = std::fopen(want, "w");
  if (r.file == nullptr) return;
  if (const char *mt = std::getenv("FABLE2_GAMEPLAY_MAX_TICKS")) {
    r.max_ticks = static_cast<uint32_t>(std::strtoul(mt, nullptr, 10));
  } else {
    r.max_ticks = 0;
  }
  r.emitted = 0;
  r.running.store(true);
  r.thread = std::thread([&r] { r.Loop(); });
}

inline void Stop() {
  auto &r = detail::recorder();
  if (!r.running.exchange(false)) return;
  if (r.thread.joinable()) r.thread.join();
  if (r.file != nullptr) {
    std::fflush(r.file);
    std::fclose(r.file);
    r.file = nullptr;
  }
}

}  // namespace gameplay_trace
