// Section 3: resolve policy - when a resolve may be dropped, and when a writeback may block the render thread.
//
// The two failures these encode both happened: a dead-resolve skip deleted the presented image (black title
// screen), and the blocking writeback round trip was taken by textures that did not need it (multi-second freezes).
#include "gpu/resolve_policy.h"

#include "harness.h"

using namespace eot::gpu::resolve_policy;

namespace {

// A resolve that is a candidate for skipping: full cover, single mip, dead for a while, dead-skip enabled.
ResolveSkipState Skippable() {
  ResolveSkipState s;
  s.skipDeadEnabled = true;
  s.deadStreak = 5;
  s.deadStreakThreshold = 3;
  s.fullCover = true;
  s.singleMip = true;
  return s;
}

WritebackState HeroWriteback() {
  WritebackState s;
  s.enabled = true;
  s.heroOnly = true;
  s.isHeroFetch = true;
  s.heroSizeOk = true;
  s.perFrameLimit = 1;
  return s;
}

}  // namespace

// --- resolve skip ------------------------------------------------------------------------------------------

TEST(Resolve_DeadFullCover_IsSkipped) {
  const ResolveSkipState s = Skippable();
  CHECK(ShouldSkipResolve(s));
  CHECK(DecideResolve(s) == ResolveVerdict::SkipDead);
}

TEST(Resolve_PresentTarget_IsNeverSkipped) {
  // The black title screen: presentation reads the front buffer without a guest draw, so any "dead" accounting
  // rates the one resolve that produces the image as 100% waste.
  ResolveSkipState s = Skippable();
  s.deadStreak = 99;
  s.isPresentTarget = true;
  CHECK(!ShouldSkipResolve(s));
  CHECK(DecideResolve(s) == ResolveVerdict::KeepPresentOrHero);
}

TEST(Resolve_HeroTarget_IsNeverSkipped) {
  // The CPU reads the hero's and dog's textures straight after the resolve.
  ResolveSkipState s = Skippable();
  s.deadStreak = 99;
  s.isHeroTarget = true;
  CHECK(!ShouldSkipResolve(s));
}

TEST(Resolve_PartialCover_IsNotSkipped) {
  // A partial resolve leaves the rest of the destination valid; dropping it changes what a later sample sees.
  ResolveSkipState s = Skippable();
  s.fullCover = false;
  CHECK(!ShouldSkipResolve(s));
  CHECK(DecideResolve(s) == ResolveVerdict::KeepPartialCover);
}

TEST(Resolve_MultiMip_IsNotSkipped) {
  ResolveSkipState s = Skippable();
  s.singleMip = false;
  CHECK(!ShouldSkipResolve(s));
  CHECK(DecideResolve(s) == ResolveVerdict::KeepMultiMip);
}

TEST(Resolve_DeadStreakBelowThreshold_IsNotSkipped) {
  ResolveSkipState s = Skippable();
  s.deadStreak = 2;
  CHECK(!ShouldSkipResolve(s));
}

TEST(Resolve_DeadStreakAtThreshold_IsSkipped) {
  ResolveSkipState s = Skippable();
  s.deadStreak = 3;
  CHECK(ShouldSkipResolve(s));
}

TEST(Resolve_DeadSkipDisabled_DoesTheResolve) {
  ResolveSkipState s = Skippable();
  s.skipDeadEnabled = false;
  CHECK(!ShouldSkipResolve(s));
}

TEST(Resolve_SameFrameRepeat_IsSkippedWhenEnabled) {
  // The scene target resolves twice per frame and half of those are counted dead; the second overwrites the first
  // before anything reads it.
  ResolveSkipState s;
  s.oncePerFrameEnabled = true;
  s.sameFrameAsLastResolve = true;
  s.fullCover = true;
  s.singleMip = true;
  CHECK(ShouldSkipResolve(s));
  CHECK(DecideResolve(s) == ResolveVerdict::SkipDuplicate);
}

TEST(Resolve_SameFrameRepeat_IsKeptWhenDisabled) {
  ResolveSkipState s;
  s.oncePerFrameEnabled = false;
  s.sameFrameAsLastResolve = true;
  s.fullCover = true;
  s.singleMip = true;
  CHECK(!ShouldSkipResolve(s));
}

TEST(Resolve_NextFrame_IsNotTreatedAsRepeat) {
  ResolveSkipState s;
  s.oncePerFrameEnabled = true;
  s.sameFrameAsLastResolve = false;
  s.fullCover = true;
  s.singleMip = true;
  CHECK(!ShouldSkipResolve(s));
}

TEST(Resolve_ProtectedBeatsEverySkipReason) {
  // Property: present/hero protection is unconditional, whatever the other inputs say.
  for (int protected_kind = 0; protected_kind < 2; ++protected_kind) {
    for (int full = 0; full <= 1; ++full) {
      for (int mip = 0; mip <= 1; ++mip) {
        for (std::uint32_t streak : {0u, 3u, 99u}) {
          for (int same = 0; same <= 1; ++same) {
            ResolveSkipState s;
            s.skipDeadEnabled = true;
            s.oncePerFrameEnabled = true;
            s.deadStreak = streak;
            s.fullCover = full != 0;
            s.singleMip = mip != 0;
            s.sameFrameAsLastResolve = same != 0;
            s.isPresentTarget = protected_kind == 0;
            s.isHeroTarget = protected_kind == 1;
            CHECK(!ShouldSkipResolve(s));
          }
        }
      }
    }
  }
}

// --- writeback ---------------------------------------------------------------------------------------------

TEST(Writeback_Hero_IsQueued) {
  CHECK(ShouldQueueWriteback(HeroWriteback()));
}

TEST(Writeback_HeroTooLarge_IsNotQueued) {
  WritebackState s = HeroWriteback();
  s.heroSizeOk = false;
  CHECK(!ShouldQueueWriteback(s));
}

TEST(Writeback_NonHeroFloat_RejectedWhenHeroOnly) {
  // The freeze: a 32_FLOAT destination took the same submit-and-wait round trip, once per frame per destination,
  // up to 3.7 MB at 1280x720, for a texture nothing reads on the CPU.
  WritebackState s;
  s.heroOnly = true;
  s.isFloat32 = true;
  s.guestSizeOk = true;
  s.hasBaseAddress = true;
  CHECK(!ShouldQueueWriteback(s));
}

TEST(Writeback_NonHeroFloat_AllowedWhenHeroOnlyDisabled) {
  WritebackState s;
  s.heroOnly = false;
  s.isFloat32 = true;
  s.guestSizeOk = true;
  s.hasBaseAddress = true;
  CHECK(ShouldQueueWriteback(s));
}

TEST(Writeback_NonFloat_RejectedEvenWithoutHeroOnly) {
  WritebackState s;
  s.heroOnly = false;
  s.isFloat32 = false;
  s.guestSizeOk = true;
  s.hasBaseAddress = true;
  CHECK(!ShouldQueueWriteback(s));
}

TEST(Writeback_TooLarge_Rejected) {
  WritebackState s;
  s.heroOnly = false;
  s.isFloat32 = true;
  s.guestSizeOk = false;
  s.hasBaseAddress = true;
  CHECK(!ShouldQueueWriteback(s));
}

TEST(Writeback_NoGuestMemory_Rejected) {
  WritebackState s;
  s.heroOnly = false;
  s.isFloat32 = true;
  s.guestSizeOk = true;
  s.hasBaseAddress = false;
  CHECK(!ShouldQueueWriteback(s));
}

TEST(Writeback_Throttle_LimitsToOnePerFramePerDestination) {
  // Each writeback drains the GPU queue; a combat scene queued dozens for the same texture in one frame.
  WritebackState s = HeroWriteback();
  s.alreadyWrittenThisFrame = true;
  CHECK(!ShouldQueueWriteback(s));
}

TEST(Writeback_ZeroPerFrame_MeansNoLimit) {
  WritebackState s = HeroWriteback();
  s.perFrameLimit = 0;
  s.alreadyWrittenThisFrame = true;
  CHECK(ShouldQueueWriteback(s));
}

TEST(Writeback_Disabled_QueuesNothing) {
  WritebackState s = HeroWriteback();
  s.enabled = false;
  CHECK(!ShouldQueueWriteback(s));
}

TEST(Writeback_Property_NonHeroNeverQueuedWithHeroOnly) {
  // Property: with heroOnly on, the only way to a blocking round trip is the hero path, three booleans at a time.
  for (int is_hero = 0; is_hero <= 1; ++is_hero) {
    for (int hero_size = 0; hero_size <= 1; ++hero_size) {
      for (int is_float = 0; is_float <= 1; ++is_float) {
        for (int guest_size = 0; guest_size <= 1; ++guest_size) {
          for (int base = 0; base <= 1; ++base) {
            WritebackState s;
            s.heroOnly = true;
            s.isHeroFetch = is_hero != 0;
            s.heroSizeOk = hero_size != 0;
            s.isFloat32 = is_float != 0;
            s.guestSizeOk = guest_size != 0;
            s.hasBaseAddress = base != 0;
            if (ShouldQueueWriteback(s)) {
              CHECK(s.isHeroFetch);
              CHECK(s.heroSizeOk);
            }
          }
        }
      }
    }
  }
}
