// Resolve policy: when a resolve may be dropped, and when a writeback must block the render thread.
//
// Both decisions were inline inside resolve.cpp / writeback.cpp, and both produced freezes and a black title
// screen. They are pure functions of a few values, so they live here where a test can assert them - and the
// modules call these, so the tests exercise the shipping decision.
//
// No plume, no rex, no Metal: this header must stay includable from a plain test binary.
#pragma once

#include <cstdint>

namespace eot::gpu::resolve_policy {

// The verdict names say what happens, not what is wrong: the first version of this had "reasons" that were really
// reasons NOT to skip, and a ShouldSkipResolve() that treated them all as skips - which would have deleted the
// presented image again, exactly the bug this file exists to prevent. The tests caught it.
enum class ResolveVerdict {
  Resolve,             // do the resolve
  SkipDead,            // full cover, unread for several resolves running: work for nobody
  SkipDuplicate,       // a second full cover in one frame overwrites the first before anything reads it
  KeepPresentOrHero,   // the presented image or a CPU-read texture: never dropped
  KeepPartialCover,    // a partial resolve leaves the rest valid, so dropping it changes what a sample sees
  KeepMultiMip,        // same reasoning per mip level
};

struct ResolveSkipState {
  bool skipDeadEnabled = false;
  std::uint32_t deadStreak = 0;           // consecutive resolves whose result was never sampled
  std::uint32_t deadStreakThreshold = 3;  // how many before one is dropped
  bool oncePerFrameEnabled = false;
  bool sameFrameAsLastResolve = false;
  bool fullCover = false;   // the resolve rect covers the whole destination mip
  bool singleMip = false;   // destination has exactly one mip level
  bool isPresentTarget = false;  // this texture is what presentation puts on screen
  bool isHeroTarget = false;     // the CPU reads this texture straight after the resolve
};

inline ResolveVerdict DecideResolve(const ResolveSkipState &s) {
  // The two never-drop cases come first, unconditionally. Getting this wrong is a black screen: the presented
  // target's per-frame resolve looks 100% dead to any accounting that only counts guest draw binds, and a
  // dead-resolve skip then deletes the only resolve that produces the image.
  if (s.isPresentTarget || s.isHeroTarget)
    return ResolveVerdict::KeepPresentOrHero;
  if (!s.fullCover)
    return ResolveVerdict::KeepPartialCover;
  if (!s.singleMip)
    return ResolveVerdict::KeepMultiMip;
  if (s.oncePerFrameEnabled && s.sameFrameAsLastResolve)
    return ResolveVerdict::SkipDuplicate;
  if (s.skipDeadEnabled && s.deadStreak >= s.deadStreakThreshold)
    return ResolveVerdict::SkipDead;
  return ResolveVerdict::Resolve;
}

inline bool ShouldSkipResolve(const ResolveSkipState &s) {
  const ResolveVerdict verdict = DecideResolve(s);
  return verdict == ResolveVerdict::SkipDead || verdict == ResolveVerdict::SkipDuplicate;
}

// A writeback submits the open command list and waits for the GPU, because the guest reads the result
// immediately. The wait's length is the depth of the queue behind it, which is how a single resolve became seconds
// of frozen world. Only the hero/dog readback actually needs that.
struct WritebackState {
  bool enabled = true;                    // fable2_resolve_writeback
  bool heroOnly = true;                   // fable2_writeback_hero_only
  bool isHeroFetch = false;               // the destination is the hero's or dog's texture
  bool heroSizeOk = false;                // within the hero texel budget
  bool isFloat32 = false;                 // the only non-hero format accepted
  bool guestSizeOk = false;               // within the guest texel budget
  bool hasBaseAddress = false;            // the destination has guest memory to write into
  std::int32_t perFrameLimit = 1;         // 0 = no limit
  bool alreadyWrittenThisFrame = false;
};

inline bool ShouldQueueWriteback(const WritebackState &s) {
  if (!s.enabled)
    return false;
  const bool hero = s.isHeroFetch && s.heroSizeOk;
  if (!hero) {
    if (s.heroOnly)
      return false;
    if (!s.isFloat32 || !s.guestSizeOk || !s.hasBaseAddress)
      return false;
  }
  if (s.perFrameLimit > 0 && s.alreadyWrittenThisFrame)
    return false;
  return true;
}

}  // namespace eot::gpu::resolve_policy
