// Section 7: the bind-path shortcuts (see gpu/bind_policy.h).
//
// Both shortcuts trade a probe for a bet that nothing changed. The tests are therefore mostly about the refusals: for
// every way the world can have moved since the previous draw, there is one test asserting the decision goes back to
// the probe. A missing refusal does not fail here - it shows up as a wrongly textured object in the game - so the
// shape of this file is "everything that must refuse", not "the happy path".
#include "gpu/bind_policy.h"

#include "harness.h"

using namespace bindpolicy;
using namespace derivedepth;

namespace {

Slot Resident(u32 va) {
  Slot s;
  s.va = va;
  s.resident = true;
  return s;
}

// A draw that binds slots 0 and 1 to two ordinary, settled textures.
Previous Usual() {
  Previous p;
  p.valid = true;
  p.mask = 0x3;
  p.samplerPolicy = 4;
  p.generation = 100;
  p.slots[0] = Resident(0x1000);
  p.slots[1] = Resident(0x2000);
  return p;
}

Now Matching(const Previous &p) {
  Now n;
  n.mask = p.mask;
  n.samplerPolicy = p.samplerPolicy;
  n.generation = p.generation;
  for (u32 i = 0; i < 16; ++i)
    n.slots[i] = p.slots[i];
  return n;
}

}  // namespace

TEST(Bind_IdenticalDrawReusesThePreviousBinding) {
  const Previous p = Usual();
  const Decision d = Decide(p, Matching(p));
  CHECK(d.Reuses());
  CHECK(d.reason == Reason::None);
}

TEST(Bind_NoCacheProbes) {
  Previous p = Usual();
  p.valid = false;
  const Decision d = Decide(p, Matching(p));
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::NoCache);
}

TEST(Bind_OneMoreSlotProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.mask = 0x7;  // the draw now also binds slot 2
  n.slots[2] = Resident(0x3000);
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::MaskChanged);
}

TEST(Bind_OneFewerSlotProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.mask = 0x1;
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::MaskChanged);
}

TEST(Bind_NewTextureCreatedSinceProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.generation = 101;  // something was created or replaced
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::GenerationChanged);
}

TEST(Bind_AnisotropyChangedProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.samplerPolicy = 8;  // the sampler indices would be built differently
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::SamplerPolicyChanged);
}

TEST(Bind_SlotRepointedProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.slots[1] = Resident(0x9000);  // same slot, a different guest texture
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::TextureMoved);
}

TEST(Bind_TextureThatWasResidentNowMissingProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.slots[0].resident = false;  // the host image went away under us
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::TextureNotResident);
}

// The four "contents can change without the slot being re-pointed" cases. Each one on its own must refuse, because
// reusing would bind a stale index to a texture that has been rewritten.

TEST(Bind_VideoPlaneProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.slots[0].mayChangeContents = true;
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::TextureMayChange);
}

TEST(Bind_PendingAliasProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.slots[0].aliasPending = true;
  CHECK(!Decide(p, n).Reuses());
}

TEST(Bind_ResolveOwnedProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.slots[1].resolveOwned = true;
  CHECK(!Decide(p, n).Reuses());
}

TEST(Bind_ResolvedLaterThisFrameProbes) {
  const Previous p = Usual();
  Now n = Matching(p);
  n.slots[1].lastResolve = true;  // it will be re-pointed after this draw
  CHECK(!Decide(p, n).Reuses());
}

TEST(Bind_UnboundSlotsAreIrrelevant) {
  const Previous p = Usual();
  Now n = Matching(p);
  // Slot 5 is not in the mask: both paths write it null, so a difference there cannot change what the shader reads.
  n.slots[5] = Resident(0xDEAD);
  n.slots[7].aliasPending = true;
  const Decision d = Decide(p, n);
  CHECK(d.Reuses());
  CHECK(d.reason == Reason::None);
}

TEST(Bind_SecondSlotMovingIsEnoughToProbe) {
  Previous p = Usual();
  p.mask = 0xFFFF;  // all sixteen slots bound, so every one is load-bearing
  for (u32 i = 0; i < 16; ++i)
    p.slots[i] = Resident(0x1000 + i);
  Now n = Matching(p);
  n.slots[15] = Resident(0x7777);  // the last one changed
  const Decision d = Decide(p, n);
  CHECK(!d.Reuses());
  CHECK(d.reason == Reason::TextureMoved);
}

// --- depth twin derivation ---------------------------------------------------------------------------------------

TEST(Derive_NothingWrittenSkipsTheBlit) {
  CHECK(ShouldSkip({true, 40, 40}));
}

TEST(Derive_AnythingWrittenDerives) {
  CHECK(!ShouldSkip({true, 41, 40}));
}

TEST(Derive_NoTwinYet) {
  CHECK(!ShouldSkip({false, 40, 40}));
}

TEST(Derive_FreshSurfaceDerives) {
  // A surface that has never been derived carries twinSerial 0 against a serial that starts at 1.
  CHECK(!ShouldSkip({true, 1, 0}));
}
