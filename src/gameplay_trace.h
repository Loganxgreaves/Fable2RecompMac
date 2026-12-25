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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

extern "C" void Fable2TracePadState(uint16_t *buttons, int16_t axes[4], uint8_t *lt, uint8_t *rt,
                                    uint8_t *connected, uint8_t *scripted);

namespace gameplay_trace {

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct StateSample {
  bool valid = false;
  uint32_t hero_entity = 0;
  bool stats_valid = false;
  bool has_money = false;
  int32_t money = 0;
  bool has_health = false;
  float health = 0.0f, max_health = 0.0f;
  bool has_renown = false;
  int32_t renown = 0;
  bool has_xp = false;
  float xp = 0.0f;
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

inline int32_t I32Raw(const uint8_t *base, uint32_t at) {
  return static_cast<int32_t>(U32Raw(base, at));
}

inline uint16_t U16Raw(const uint8_t *base, uint32_t at) {
  if (base == nullptr || at == 0) return 0u;
  return __builtin_bswap16(*reinterpret_cast<const volatile uint16_t *>(base + at));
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

// ---------------------------------------------------------------------------------------------
// Event readbacks (docs/GAMEPLAY-SCHEMA.md §2.3 / §3). Pure reads of the guest's own data:
//   * hero components (CECMoney 81, CECHealth 36, CECStats 57, CECExperience 164, CECInventory 13,
//     CECQuestLog 102) through the entity component table (presence bitmap +0x24, sorted {id, ptr}
//     pairs +0x48/+0x4C, accelerator bytes +0x8C);
//   * the TopBox front record (GUI+32 -> HUD+88 -> channels -> record/provider) for dialogue/info
//     boxes: title Babel tag hash at +4 and provider body tags/classes;
//   * active Gameface presentations (GUI+16 -> AKPlayer+72 array, root active bit 0x2000 at
//     root+0x1C) for screen open/close events;
//   * the HUD `Subtitles` text element (GUI registry 6) as a hashed resolved string.
// Text is emitted as 32-bit FNV-1 hashes (`text:<8hex>`, `literal:<8hex>`), never literal game
// strings. Hashes of Babel tags match the guest's own Fnv1(name) convention (multiply then xor).
// ---------------------------------------------------------------------------------------------

inline uint32_t Fnv1Byte(uint32_t h, uint8_t c) { return (h * 0x01000193u) ^ c; }

inline uint32_t Fnv1String(const char *s) {
  uint32_t h = 0x811C9DC5u;
  for (; s != nullptr && *s != 0; ++s) h = Fnv1Byte(h, static_cast<uint8_t>(*s));
  return h;
}

inline std::string Hex8(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf);
}

inline void AppendJsonString(std::string &out, const std::string &s) {
  out += '"';
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  out += '"';
}

// C-string handle: handle_field -> block -> char* (the game's `char***` form).
inline uint32_t HashCStringHandle(const uint8_t *base, uint32_t handle_field, uint32_t cap = 160) {
  const uint32_t inner = U32Raw(base, handle_field);
  if (!Plausible(inner)) return 0u;
  const uint32_t chars = U32Raw(base, inner);
  if (!Plausible(chars)) return 0u;
  uint32_t h = 0x811C9DC5u;
  bool any = false;
  for (uint32_t i = 0; i < cap; ++i) {
    const uint8_t c = U8Raw(base, chars + i);
    if (c == 0u) break;
    h = Fnv1Byte(h, c);
    any = true;
  }
  return any ? h : 0u;
}

// Refcounted LHString wide handle: handle_field -> block -> {u32 chars, u32 length, ...} with
// UTF-16 big-endian code units. Decode the basic plane to UTF-8 bytes and FNV-1 those bytes.
inline uint32_t HashWideStringHandle(const uint8_t *base, uint32_t handle_field, uint32_t cap = 160) {
  const uint32_t block = U32Raw(base, handle_field);
  if (!Plausible(block)) return 0u;
  const uint32_t chars = U32Raw(base, block);
  if (!Plausible(chars)) return 0u;
  uint32_t len = U32Raw(base, block + 4u);
  if (len > cap) len = cap;
  uint32_t h = 0x811C9DC5u;
  bool any = false;
  for (uint32_t i = 0; i < len; ++i) {
    const uint16_t unit = U16Raw(base, chars + i * 2u);
    if (unit == 0u) break;
    any = true;
    if (unit < 0x80u) {
      h = Fnv1Byte(h, static_cast<uint8_t>(unit));
    } else if (unit < 0x800u) {
      h = Fnv1Byte(h, static_cast<uint8_t>(0xC0u | (unit >> 6)));
      h = Fnv1Byte(h, static_cast<uint8_t>(0x80u | (unit & 0x3Fu)));
    } else {
      h = Fnv1Byte(h, static_cast<uint8_t>(0xE0u | (unit >> 12)));
      h = Fnv1Byte(h, static_cast<uint8_t>(0x80u | ((unit >> 6) & 0x3Fu)));
      h = Fnv1Byte(h, static_cast<uint8_t>(0x80u | (unit & 0x3Fu)));
    }
  }
  return any ? h : 0u;
}

inline uint32_t EntityComponent(const uint8_t *base, uint32_t entity, uint32_t id) {
  if (!Plausible(entity) || id >= 512u) return 0u;
  const uint32_t presence = U32Raw(base, entity + 0x24u + (id / 32u) * 4u);
  if (((presence >> (id % 32u)) & 1u) == 0u) return 0u;
  const uint32_t pairs = U32Raw(base, entity + 0x48u);
  const uint32_t pairs_end = U32Raw(base, entity + 0x4Cu);
  if (!Plausible(pairs) || pairs_end < pairs || (pairs_end - pairs) > 8u * 512u) return 0u;
  const uint32_t accelerator = U32Raw(base, entity + 0x8Cu);
  if (Plausible(accelerator)) {
    const uint32_t slot = U8Raw(base, accelerator + id);
    const uint32_t at = pairs + 8u * slot;
    if (at + 8u <= pairs_end && U32Raw(base, at) == id) {
      const uint32_t component = U32Raw(base, at + 4u);
      if (Plausible(component)) return component;
    }
  }
  for (uint32_t at = pairs; at + 8u <= pairs_end; at += 8u) {
    if (U32Raw(base, at) == id) {
      const uint32_t component = U32Raw(base, at + 4u);
      if (Plausible(component)) return component;
    }
  }
  return 0u;
}

inline void ReadHeroStats(const uint8_t *base, uint32_t hero, StateSample *s) {
  if (!Plausible(hero)) return;
  bool any = false;
  if (const uint32_t money = EntityComponent(base, hero, 81u)) {
    s->has_money = true;
    s->money = I32Raw(base, money + 0x0Cu);
    any = true;
  }
  if (const uint32_t health = EntityComponent(base, hero, 36u)) {
    const float h = F32Raw(base, health + 0x14u);
    const float m = F32Raw(base, health + 0x1Cu);
    if (std::isfinite(h) && std::isfinite(m)) {
      s->has_health = true;
      s->health = h;
      s->max_health = m;
      any = true;
    }
  }
  if (const uint32_t stats = EntityComponent(base, hero, 57u)) {
    s->has_renown = true;
    s->renown = I32Raw(base, stats + 0x1Cu);
    any = true;
  }
  if (const uint32_t experience = EntityComponent(base, hero, 164u)) {
    const uint32_t earned = U32Raw(base, experience + 0x20u);
    if (Plausible(earned)) {
      float total = 0.0f;
      bool ok = false;
      for (uint32_t pool = 0; pool < 4u; ++pool) {
        const float v = F32Raw(base, earned + 4u * pool);
        if (std::isfinite(v)) {
          total += v;
          ok = true;
        }
      }
      if (ok) {
        s->has_xp = true;
        s->xp = total;
        any = true;
      }
    }
  }
  s->stats_valid = any;
}

struct InventorySnap {
  std::map<uint32_t, uint32_t> counts;  // GDB record id -> summed count
};

inline bool ReadInventory(const uint8_t *base, uint32_t hero, InventorySnap *out) {
  out->counts.clear();
  if (!Plausible(hero)) return false;
  const uint32_t inventory = EntityComponent(base, hero, 13u);
  if (!Plausible(inventory)) return false;
  const uint32_t sentinel = U32Raw(base, inventory + 0x10u);
  if (!Plausible(sentinel)) return false;
  uint32_t node = U32Raw(base, sentinel);
  for (uint32_t guard = 0; guard < 4096u && Plausible(node) && node != sentinel; ++guard) {
    const uint32_t item = U32Raw(base, node + 8u);
    if (Plausible(item)) {
      const uint32_t record = U32Raw(base, item + 0x04u);
      const uint32_t count = U32Raw(base, item + 0x0Cu);
      if (record != 0u) out->counts[record] += count;
    }
    node = U32Raw(base, node);
  }
  return true;
}

struct QuestSnap {
  uint32_t name_hash = 0;
  uint32_t record = 0;
  uint32_t flags = 0;
  int32_t reward_renown = 0;
  int32_t reward_money = 0;
  uint32_t objective_param = 0;
  float days_remaining = 0.0f;
  uint32_t tasks = 0;
  uint32_t task_hash = 0;
  bool task_done = false;

  bool operator==(const QuestSnap &o) const {
    return record == o.record && flags == o.flags && reward_renown == o.reward_renown &&
           reward_money == o.reward_money && objective_param == o.objective_param &&
           days_remaining == o.days_remaining && tasks == o.tasks && task_hash == o.task_hash &&
           task_done == o.task_done;
  }
};

inline bool ReadQuests(const uint8_t *base, uint32_t hero, std::map<uint32_t, QuestSnap> *out) {
  out->clear();
  if (!Plausible(hero)) return false;
  const uint32_t log = EntityComponent(base, hero, 102u);
  if (!Plausible(log)) return false;
  const uint32_t begin = U32Raw(base, log + 0x10u);
  const uint32_t end = U32Raw(base, log + 0x14u);
  if (begin == 0u && end == 0u) return true;
  if (!Plausible(begin) || !Plausible(end) || end < begin) return false;
  const uint32_t span = end - begin;
  if ((span % 12u) != 0u || (span / 12u) > 512u) return false;
  for (uint32_t at = begin; at < end; at += 12u) {
    const uint32_t quest = U32Raw(base, at + 4u);
    if (!Plausible(quest)) continue;
    uint32_t name_hash = U32Raw(base, at);
    if (name_hash == 0u) name_hash = quest;
    QuestSnap q;
    q.name_hash = name_hash;
    q.record = U32Raw(base, quest + 4u);
    q.flags |= U8Raw(base, quest + 12u) != 0u ? 1u : 0u;   // Unlocked
    q.flags |= U8Raw(base, quest + 13u) != 0u ? 64u : 0u;  // Active
    q.flags |= U8Raw(base, quest + 20u) != 0u ? 32u : 0u;  // Primary
    q.flags |= U8Raw(base, quest + 21u) != 0u ? 2u : 0u;   // Completed
    q.flags |= U8Raw(base, quest + 22u) != 0u ? 4u : 0u;   // Failed
    q.flags |= U8Raw(base, quest + 77u) != 0u ? 8u : 0u;   // AppearOnWorldMap
    q.flags |= U8Raw(base, quest + 78u) != 0u ? 16u : 0u;  // Viewed
    q.reward_renown = I32Raw(base, quest + 32u);
    q.reward_money = I32Raw(base, quest + 36u);
    q.objective_param = U32Raw(base, quest + 40u);
    const float days = F32Raw(base, quest + 44u);
    q.days_remaining = std::isfinite(days) ? days : 0.0f;
    const uint32_t tasks = U32Raw(base, quest + 104u);
    const uint32_t tasks_end = U32Raw(base, quest + 108u);
    if (Plausible(tasks) && tasks_end > tasks && ((tasks_end - tasks) % 8u) == 0u &&
        (tasks_end - tasks) <= 0x400u) {
      q.tasks = (tasks_end - tasks) / 8u;
      const uint32_t last = tasks_end - 8u;
      q.task_hash = HashCStringHandle(base, last);
      q.task_done = U8Raw(base, last + 4u) != 0u;
    }
    (*out)[name_hash] = q;
  }
  return true;
}

struct TopBoxSnap {
  bool present = false;
  uint32_t title_hash = 0;
  uint32_t record_hash = 0;
  uint32_t cls = 0xFFu;
  uint32_t body = 0;
  uint32_t body2 = 0;
  uint32_t body3 = 0;
  bool show_a = false, hold_a = false, show_y = false, hold_y = false;
  uint32_t remaining_ms = 0;

  bool SameContent(const TopBoxSnap &o) const {
    return present == o.present && title_hash == o.title_hash && cls == o.cls && body == o.body &&
           body2 == o.body2 && body3 == o.body3 && show_a == o.show_a && hold_a == o.hold_a &&
           show_y == o.show_y && hold_y == o.hold_y && record_hash == o.record_hash;
  }
};

inline TopBoxSnap ReadTopBox(const uint8_t *base) {
  TopBoxSnap s;
  const uint32_t gui = U32Raw(base, 0x83496B08u);
  if (!Plausible(gui)) return s;
  const uint32_t hud = U32Raw(base, gui + 32u);
  if (!Plausible(hud)) return s;
  const uint32_t manager = U32Raw(base, hud + 88u);
  if (!Plausible(manager)) return s;
  // Hidden by a script: manager+0 or manager+1 keeps the records but hides the group.
  if (U8Raw(base, manager) != 0u || U8Raw(base, manager + 1u) != 0u) return s;
  const uint32_t channels_begin = U32Raw(base, manager + 8u);
  const uint32_t channels_end = U32Raw(base, manager + 12u);
  if (!Plausible(channels_begin) || channels_end < channels_begin ||
      (channels_end - channels_begin) > 16u * 4u)
    return s;
  uint32_t record = 0u;
  for (uint32_t at = channels_begin; at < channels_end && record == 0u; at += 4u) {
    const uint32_t list = U32Raw(base, at);
    if (!Plausible(list)) continue;
    const uint32_t begin = U32Raw(base, list + 4u);
    const uint32_t end = U32Raw(base, list + 8u);
    if (!Plausible(begin) || end <= begin || ((end - begin) & ~3u) == 0u) continue;
    const uint32_t last = U32Raw(base, end - 4u);
    if (Plausible(last)) record = last;
  }
  if (!Plausible(record)) return s;
  s.present = true;
  s.record_hash = U32Raw(base, record);
  s.title_hash = U32Raw(base, record + 4u);
  s.show_a = U8Raw(base, record + 16u) != 0u;
  s.hold_a = U8Raw(base, record + 17u) != 0u;
  s.show_y = U8Raw(base, record + 24u) != 0u;
  s.hold_y = U8Raw(base, record + 25u) != 0u;
  const float rem = F32Raw(base, record + 12u);
  s.remaining_ms = (std::isfinite(rem) && rem > 0.0f) ? static_cast<uint32_t>(rem) : 0u;
  const uint32_t provider = U32Raw(base, record + 8u);
  if (!Plausible(provider)) return s;
  const uint32_t vtable = U32Raw(base, provider);
  if (vtable == 0x820A4268u) {
    s.cls = 0u;
    s.body = U32Raw(base, provider + 4u);
  } else if (vtable == 0x820A4270u) {
    s.cls = 1u;
    s.body = U32Raw(base, provider + 4u);
    s.body2 = U32Raw(base, provider + 8u);
    s.body3 = U32Raw(base, provider + 12u);
  } else if (vtable == 0x820A4278u) {
    s.cls = 2u;
    s.body = U32Raw(base, provider + 4u);
    s.body2 = U32Raw(base, provider + 8u);
  } else if (vtable == 0x820A16F0u) {
    s.cls = 3u;
    s.body = HashWideStringHandle(base, provider + 8u);
  }
  return s;
}

inline bool ReadUiScreens(const uint8_t *base, std::set<std::string> *out) {
  out->clear();
  const uint32_t gui = U32Raw(base, 0x83496B08u);
  if (!Plausible(gui)) return false;
  const uint32_t player = U32Raw(base, gui + 16u);
  if (!Plausible(player)) return false;
  const uint32_t array = U32Raw(base, player + 72u);
  const uint32_t count = U32Raw(base, player + 80u);
  if (!Plausible(array) || count > 256u) return false;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t presentation = U32Raw(base, array + i * 4u);
    if (!Plausible(presentation)) continue;
    const uint32_t root = U32Raw(base, presentation + 500u);
    if (!Plausible(root)) continue;
    if ((U16Raw(base, root + 0x1Cu) & 0x2000u) == 0u) continue;  // root active bit
    // The two presentation-level suppression bytes are INVERTED (0 is live, 1 is parked):
    // pausemainmenu.bgf and menucycler.bgf stay in the registry with +872/+873 set while hidden.
    if (U8Raw(base, presentation + 872u) != 0u || U8Raw(base, presentation + 873u) != 0u) continue;
    const uint32_t name_ptr = U32Raw(base, presentation + 12u);
    const uint32_t len = U16Raw(base, presentation + 16u);
    if (!Plausible(name_ptr) || len == 0u || len > 200u) continue;
    std::string name;
    for (uint32_t j = 0; j < len; ++j) {
      const char c = static_cast<char>(U8Raw(base, name_ptr + j));
      if (c == 0) break;
      name.push_back(c);
    }
    const std::size_t slash = name.find_last_of("/\\");
    if (slash != std::string::npos) name = name.substr(slash + 1);
    for (char &c : name) {
      const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                      c == '_' || c == '-' || c == '.';
      if (!ok) c = '_';
    }
    if (!name.empty()) out->insert(name);
  }
  return true;
}

inline bool ReadHudTextHash(const uint8_t *base, uint32_t wanted_key, uint32_t *out_hash) {
  *out_hash = 0u;
  const uint32_t gui = U32Raw(base, 0x83496B08u);
  if (!Plausible(gui)) return false;
  const uint32_t manager = U32Raw(base, gui + 0x20u);
  if (!Plausible(manager)) return false;
  const uint32_t vector = U32Raw(base, manager + 0x20u);
  if (!Plausible(vector)) return false;
  const uint32_t begin = U32Raw(base, vector + 28u);
  const uint32_t end = U32Raw(base, vector + 32u);
  if (!Plausible(begin) || end <= begin || (end - begin) > 0x400u) return false;
  constexpr uint32_t kTextRegistry = 6u;  // HUD text elements
  if (((end - begin) / 4u) <= kTextRegistry) return false;
  const uint32_t registry = U32Raw(base, begin + kTextRegistry * 4u);
  if (!Plausible(registry)) return false;
  const uint32_t head = U32Raw(base, registry + 8u);
  if (!Plausible(head)) return false;
  const uint32_t root = U32Raw(base, head + 4u);
  if (!Plausible(root)) return false;
  uint32_t stack[64];
  uint32_t depth = 0;
  stack[depth++] = root;
  bool found = false;
  while (depth > 0 && !found) {
    const uint32_t node = stack[--depth];
    if (!Plausible(node) || U8Raw(base, node + 21u) != 0u) continue;  // _Isnil
    const uint32_t key = U32Raw(base, node + 12u);
    const uint32_t record = U32Raw(base, node + 16u);
    if (key == wanted_key && Plausible(record)) {
      const uint32_t elements = U32Raw(base, record + 4u);
      const uint32_t elements_end = U32Raw(base, record + 8u);
      if (Plausible(elements) && elements_end > elements) {
        const uint32_t element = U32Raw(base, elements);
        if (Plausible(element)) {
          *out_hash = HashWideStringHandle(base, element + 0x10u);
          found = true;
          break;
        }
      }
    }
    if (depth + 2u <= 64u) {
      stack[depth++] = U32Raw(base, node + 0u);
      stack[depth++] = U32Raw(base, node + 8u);
    }
  }
  return found;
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
    s.hero_entity = hero;
    s.valid = true;
    ReadHeroStats(base, hero, &s);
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
  line += "}";
  if (s.stats_valid) {
    line += ",\"stats\":{";
    bool first = true;
    auto key = [&line, &first](const char *k) {
      if (!first) line += ',';
      first = false;
      line += '"';
      line += k;
      line += "\":";
    };
    if (s.has_money) { key("money"); line += std::to_string(s.money); }
    if (s.has_health) {
      key("health"); AppendFloat(line, s.health);
      key("max_health"); AppendFloat(line, s.max_health);
    }
    if (s.has_renown) { key("renown"); line += std::to_string(s.renown); }
    if (s.has_xp) { key("xp"); AppendFloat(line, s.xp); }
    line += "}";
  }
  line += ",\"world\":{\"time\":"; AppendFloat(line, s.world_time);
  line += ",\"world_tick\":" + std::to_string(s.world_tick);
  line += ",\"game_tick\":" + std::to_string(s.game_tick);
  line += "}}\n";
  std::fputs(line.c_str(), f);
  std::fflush(f);
}

inline void EmitEvent(std::string &out, uint32_t tick, const char *kind, const std::string &id,
                      const char *name, const std::string &value_json, const std::string &data_json) {
  out += "{\"type\":\"event\",\"tick\":";
  out += std::to_string(tick);
  out += ",\"t\":";
  AppendFloat(out, static_cast<float>(tick) / 15.0f);
  out += ",\"kind\":";
  AppendJsonString(out, kind);
  out += ",\"id\":";
  AppendJsonString(out, id);
  out += ",\"name\":";
  AppendJsonString(out, name);
  out += ",\"value\":";
  out += value_json;
  out += ",\"data\":";
  out += data_json;
  out += "}\n";
}

inline std::string Quoted(const std::string &s) {
  std::string out;
  AppendJsonString(out, s);
  return out;
}

inline int64_t Cents(float v) { return static_cast<int64_t>(std::llround(static_cast<double>(v) * 100.0)); }
inline int64_t Tenths(float v) { return static_cast<int64_t>(std::llround(static_cast<double>(v) * 10.0)); }

struct EventState {
  bool initialized = false;
  bool have_money = false;
  int32_t money = 0;
  bool have_health = false;
  int64_t health_c = 0, max_health_c = 0;
  bool have_renown = false;
  int32_t renown = 0;
  bool have_xp = false;
  int64_t xp_10 = 0;
  bool have_inv = false;
  std::map<uint32_t, uint32_t> inv;
  bool have_quests = false;
  std::map<uint32_t, QuestSnap> quests;
  bool have_ui = false;
  std::set<std::string> ui;
  bool have_topbox = false;
  TopBoxSnap topbox;
  bool have_subtitle = false;
  uint32_t subtitle_hash = 0;
};

inline std::string QuestData(const QuestSnap &q) {
  std::string d = "{\"record\":\"" + Hex8(q.record) + "\",\"flags\":" + std::to_string(q.flags);
  d += ",\"money\":" + std::to_string(q.reward_money);
  d += ",\"renown\":" + std::to_string(q.reward_renown);
  d += ",\"objective\":" + std::to_string(q.objective_param);
  char days[32];
  std::snprintf(days, sizeof(days), "%.2f", static_cast<double>(q.days_remaining));
  d += ",\"days\":";
  d += days;
  d += ",\"tasks\":" + std::to_string(q.tasks);
  d += ",\"task\":\"" + Hex8(q.task_hash) + "\",\"done\":";
  d += q.task_done ? "true" : "false";
  d += "}";
  return d;
}

inline std::string TopBoxData(const TopBoxSnap &t) {
  std::string d = "{\"class\":" + std::to_string(t.cls);
  d += ",\"title\":\"" + Hex8(t.title_hash) + "\"";
  d += ",\"body2\":\"" + Hex8(t.body2) + "\"";
  d += ",\"body3\":\"" + Hex8(t.body3) + "\"";
  d += ",\"show_a\":";
  d += t.show_a ? "true" : "false";
  d += ",\"hold_a\":";
  d += t.hold_a ? "true" : "false";
  d += ",\"show_y\":";
  d += t.show_y ? "true" : "false";
  d += ",\"hold_y\":";
  d += t.hold_y ? "true" : "false";
  d += "}";
  return d;
}

inline std::string TopBoxId(const TopBoxSnap &t) {
  return t.title_hash != 0u ? ("text:" + Hex8(t.title_hash)) : ("box:" + Hex8(t.record_hash));
}

inline std::string TopBoxValue(const TopBoxSnap &t) {
  if (t.body == 0u) return "null";
  return Quoted((t.cls == 3u ? "literal:" : "text:") + Hex8(t.body));
}

// Snapshot the event sources, diff against the previous tick and append ordered event lines.
// Order inside a tick is fixed: money, stats, inventory, quests, UI screens, subtitle, TopBox.
inline void CollectEvents(const uint8_t *base, const StateSample &s, uint32_t tick, EventState *st,
                          std::string *out, bool debug) {
  InventorySnap inv;
  const bool inv_ok = ReadInventory(base, s.hero_entity, &inv);
  std::map<uint32_t, QuestSnap> quests;
  const bool quests_ok = ReadQuests(base, s.hero_entity, &quests);
  std::set<std::string> ui;
  const bool ui_ok = ReadUiScreens(base, &ui);
  const TopBoxSnap top = ReadTopBox(base);
  uint32_t subtitle_hash = 0;
  const bool subtitle_ok = ReadHudTextHash(base, Fnv1String("Subtitles"), &subtitle_hash);

  if (!st->initialized) {
    st->initialized = true;
    if (s.has_money) { st->have_money = true; st->money = s.money; }
    if (s.has_health) {
      st->have_health = true;
      st->health_c = Cents(s.health);
      st->max_health_c = Cents(s.max_health);
    }
    if (s.has_renown) { st->have_renown = true; st->renown = s.renown; }
    if (s.has_xp) { st->have_xp = true; st->xp_10 = Tenths(s.xp); }
    if (inv_ok) { st->have_inv = true; st->inv = inv.counts; }
    if (quests_ok) { st->have_quests = true; st->quests = quests; }
    if (ui_ok) { st->have_ui = true; st->ui = ui; }
    st->have_topbox = true;
    st->topbox = top;
    if (subtitle_ok) { st->have_subtitle = true; st->subtitle_hash = subtitle_hash; }
    if (debug) {
      std::string dbg = "[gameplay-trace] baseline hero=" + Hex8(s.hero_entity);
      if (s.has_money) dbg += " money=" + std::to_string(s.money);
      if (s.has_health) {
        char hb[64];
        std::snprintf(hb, sizeof(hb), " health=%.2f/%.2f", static_cast<double>(s.health),
                      static_cast<double>(s.max_health));
        dbg += hb;
      }
      if (s.has_renown) dbg += " renown=" + std::to_string(s.renown);
      if (s.has_xp) {
        char xb[40];
        std::snprintf(xb, sizeof(xb), " xp=%.1f", static_cast<double>(s.xp));
        dbg += xb;
      }
      dbg += " inv=" + std::to_string(inv.counts.size()) +
             (inv_ok ? "" : "(unreadable)");
      dbg += " quests=" + std::to_string(quests.size()) + (quests_ok ? "" : "(unreadable)");
      for (const auto &kv : quests) {
        dbg += " [q=" + Hex8(kv.first) + ",flags=" + std::to_string(kv.second.flags) +
               ",tasks=" + std::to_string(kv.second.tasks) + ",task=" + Hex8(kv.second.task_hash) + "]";
      }
      dbg += " ui=";
      for (const auto &name : ui) dbg += name + ",";
      dbg += " topbox=";
      if (top.present) {
        dbg += "present:title=" + Hex8(top.title_hash) + ",cls=" + std::to_string(top.cls) +
               ",body=" + Hex8(top.body) + ",body2=" + Hex8(top.body2) + ",showA=" +
               (top.show_a ? "1" : "0") + ",holdA=" + (top.hold_a ? "1" : "0");
      } else {
        dbg += "absent";
      }
      dbg += " subtitle=" + Hex8(subtitle_hash) + (subtitle_ok ? "" : "(unreadable)");
      dbg += "\n";
      std::fputs(dbg.c_str(), stderr);
    }
    return;
  }

  if (s.has_money) {
    if (st->have_money && s.money != st->money) {
      const int32_t delta = s.money - st->money;
      EmitEvent(*out, tick, "money", "hero", "changed", std::to_string(s.money),
                "{\"delta\":" + std::to_string(delta) + "}");
    }
    st->have_money = true;
    st->money = s.money;
  }
  if (s.has_health) {
    const int64_t hc = Cents(s.health), mc = Cents(s.max_health);
    char buf[32];
    if (st->have_health && hc != st->health_c) {
      std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(s.health));
      EmitEvent(*out, tick, "stat", "hero", "health", buf, "{}");
    }
    if (st->have_health && mc != st->max_health_c) {
      std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(s.max_health));
      EmitEvent(*out, tick, "stat", "hero", "max_health", buf, "{}");
    }
    st->have_health = true;
    st->health_c = hc;
    st->max_health_c = mc;
  }
  if (s.has_renown) {
    if (st->have_renown && s.renown != st->renown) {
      EmitEvent(*out, tick, "stat", "hero", "renown", std::to_string(s.renown), "{}");
    }
    st->have_renown = true;
    st->renown = s.renown;
  }
  if (s.has_xp) {
    const int64_t x10 = Tenths(s.xp);
    if (st->have_xp && x10 != st->xp_10) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(s.xp));
      EmitEvent(*out, tick, "stat", "hero", "xp", buf, "{}");
    }
    st->have_xp = true;
    st->xp_10 = x10;
  }

  if (inv_ok) {
    if (!st->have_inv) {
      st->have_inv = true;
      st->inv = inv.counts;
    } else {
      std::set<uint32_t> ids;
      for (const auto &kv : st->inv) ids.insert(kv.first);
      for (const auto &kv : inv.counts) ids.insert(kv.first);
      for (const uint32_t id : ids) {
        const uint32_t before = st->inv.count(id) ? st->inv[id] : 0u;
        const uint32_t after = inv.counts.count(id) ? inv.counts[id] : 0u;
        if (after == before) continue;
        const char *name = after > before ? "add" : "remove";
        const int64_t delta = static_cast<int64_t>(after) - static_cast<int64_t>(before);
        EmitEvent(*out, tick, "inventory", "item:" + Hex8(id), name, std::to_string(after),
                  "{\"delta\":" + std::to_string(delta) + "}");
      }
      st->inv = inv.counts;
    }
  }

  if (quests_ok) {
    if (!st->have_quests) {
      st->have_quests = true;
      st->quests = quests;
    } else {
      for (const auto &kv : quests) {
        const QuestSnap &q = kv.second;
        const std::string id = "quest:" + Hex8(kv.first);
        auto it = st->quests.find(kv.first);
        if (it == st->quests.end()) {
          EmitEvent(*out, tick, "quest", id, "accept", "null", QuestData(q));
          if ((q.flags & 2u) != 0u) EmitEvent(*out, tick, "quest", id, "complete", "null", QuestData(q));
          if ((q.flags & 4u) != 0u) EmitEvent(*out, tick, "quest", id, "fail", "null", QuestData(q));
        } else {
          const QuestSnap &prev = it->second;
          if ((q.flags & 2u) != 0u && (prev.flags & 2u) == 0u)
            EmitEvent(*out, tick, "quest", id, "complete", "null", QuestData(q));
          if ((q.flags & 4u) != 0u && (prev.flags & 4u) == 0u)
            EmitEvent(*out, tick, "quest", id, "fail", "null", QuestData(q));
          if (q.task_hash != prev.task_hash || q.tasks != prev.tasks ||
              q.objective_param != prev.objective_param || q.task_done != prev.task_done)
            EmitEvent(*out, tick, "quest", id, "objective", Quoted("task:" + Hex8(q.task_hash)),
                      QuestData(q));
        }
      }
      st->quests = quests;
    }
  }

  if (ui_ok) {
    if (!st->have_ui) {
      st->have_ui = true;
      st->ui = ui;
    } else {
      for (const auto &name : ui) {
        if (!st->ui.count(name))
          EmitEvent(*out, tick, "ui", "screen:" + name, "open", "null", "{}");
      }
      for (const auto &name : st->ui) {
        if (!ui.count(name))
          EmitEvent(*out, tick, "ui", "screen:" + name, "close", "null", "{}");
      }
      st->ui = ui;
    }
  }

  if (subtitle_ok) {
    if (!st->have_subtitle) {
      st->have_subtitle = true;
      st->subtitle_hash = subtitle_hash;
    } else if (subtitle_hash != st->subtitle_hash) {
      EmitEvent(*out, tick, "ui", "hud:subtitles", "update",
                subtitle_hash != 0u ? Quoted("text:" + Hex8(subtitle_hash)) : "null", "{}");
      st->subtitle_hash = subtitle_hash;
    }
  }

  if (!st->have_topbox) {
    st->have_topbox = true;
    st->topbox = top;
  } else if (!st->topbox.SameContent(top)) {
    const TopBoxSnap prev = st->topbox;
    if (prev.present && top.present &&
        (prev.title_hash != top.title_hash || prev.record_hash != top.record_hash)) {
      EmitEvent(*out, tick, "dialogue", TopBoxId(prev), "end", "null", "{}");
      EmitEvent(*out, tick, "dialogue", TopBoxId(top), "start", TopBoxValue(top), TopBoxData(top));
    } else if (top.present) {
      EmitEvent(*out, tick, "dialogue", TopBoxId(top), prev.present ? "line" : "start",
                TopBoxValue(top), TopBoxData(top));
    } else if (prev.present) {
      EmitEvent(*out, tick, "dialogue", TopBoxId(prev), "end", "null", "{}");
    }
    st->topbox = top;
  }
}

struct Recorder {
  std::atomic<bool> running{false};
  bool debug = false;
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
    EventState events;
    const char *arm = std::getenv("FABLE2_GAMEPLAY_TRACE_ARM");
    const char *arm_note = (arm != nullptr && *arm != 0) ? arm : nullptr;
    while (running.load(std::memory_order_relaxed)) {
      if (arm_note != nullptr) {
        std::FILE *probe = std::fopen(arm_note, "rb");
        if (probe == nullptr) {
          std::this_thread::sleep_for(5ms);
          continue;
        }
        std::fclose(probe);
      }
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
          std::string event_lines;
          CollectEvents(base, s, emitted, &events, &event_lines, debug);
          if (!event_lines.empty()) std::fputs(event_lines.c_str(), file);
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
  if (const char *dbg = std::getenv("FABLE2_GAMEPLAY_DEBUG")) {
    r.debug = (*dbg != 0 && *dbg != '0');
  } else {
    r.debug = false;
  }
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
