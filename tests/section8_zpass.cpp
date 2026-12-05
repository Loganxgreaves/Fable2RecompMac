// Section 8: the emulated Z pass (see gpu/zpass_policy.h).
//
// This is the filter that decides which of the scene's draws get replayed depth-only so the screen shadow mask can
// read this frame's depth. It is unusual among the policies here in that both directions of a mistake are visible:
//
//   * leaving a draw out  -> the mask is missing an occluder (a shadow that should be there, is not)
//   * taking a draw in    -> the mask occludes against depth the real pass never wrote (a shadow that should not be
//                            there, or a hole in one)
//
// The second is worse, so every rule below is expressed as "refuse unless the replay can reproduce this draw's effect
// on the depth buffer exactly".
#include "gpu/zpass_policy.h"

#include "harness.h"

using namespace zpass;

namespace {

// A draw the replay can reproduce: ordinary geometry, depth test and write on, LEQUAL.
Draw Usual() {
  Draw d;
  d.hasVertexShader = true;
  d.depthTest = true;
  d.depthWrite = true;
  d.func = DepthFunc::LessEqual;
  return d;
}

Trigger PsReadingSlot(u32 slot, u32 key) {
  Trigger t;
  t.hasPixelShader = true;
  t.textureFetchMask = 1u << slot;
  t.texHeaderMask = 1u << slot;
  t.slotKeys[slot] = key;
  return t;
}

Resolve DepthResolve(u32 format, u32 key) {
  Resolve r;
  r.hasDestFetch = true;
  r.hasSource = true;
  r.destFormat = format;
  r.destKey = key;
  return r;
}

constexpr u32 kD24S8 = 0x31, kD24S8Float = 0x32, kD32Float = 0x2E;
const DepthFormats kFormats{kD24S8, kD24S8Float};

}  // namespace

// --- which draws may be replayed ---------------------------------------------------------------------------------

TEST(ZPass_AnOrdinaryDepthWriteIsReplayed) {
  const Decision d = Decide(Usual());
  CHECK(d.Includes());
  CHECK(d.reason == Reason::None);
}

TEST(ZPass_RectListIsNotGeometry) {
  Draw d = Usual();
  d.hasRectList = true;
  const Decision r = Decide(d);
  CHECK(!r.Includes());
  CHECK(r.reason == Reason::RectList);
}

TEST(ZPass_NoVertexShader) {
  Draw d = Usual();
  d.hasVertexShader = false;
  CHECK(Decide(d).reason == Reason::NoVertexShader);
}

TEST(ZPass_DepthTestOff) {
  Draw d = Usual();
  d.depthTest = false;
  const Decision r = Decide(d);
  CHECK(!r.Includes());
  CHECK(r.reason == Reason::NoDepthTest);
}

TEST(ZPass_DepthWriteOff) {
  // Tested but masked: it reads depth and writes nothing, so replaying it cannot help the mask.
  Draw d = Usual();
  d.depthWrite = false;
  const Decision r = Decide(d);
  CHECK(!r.Includes());
  CHECK(r.reason == Reason::NoDepthWrite);
}

TEST(ZPass_DepthFuncThatRejectsPixels) {
  // Anything that can fail the comparison rejects a fragment that the real pass would have written.
  for (const DepthFunc f : {DepthFunc::Never, DepthFunc::Less, DepthFunc::Equal, DepthFunc::Greater,
                            DepthFunc::NotEqual}) {
    Draw d = Usual();
    d.func = f;
    const Decision r = Decide(d);
    CHECK(!r.Includes());
    CHECK(r.reason == Reason::DepthFuncRejectsPixels);
  }
}

TEST(ZPass_DepthFuncsThatAlwaysWrite) {
  for (const DepthFunc f : {DepthFunc::LessEqual, DepthFunc::GreaterEqual, DepthFunc::Always}) {
    Draw d = Usual();
    d.func = f;
    CHECK(Decide(d).Includes());
  }
}

TEST(ZPass_StencilTestThatCanReject) {
  // Front face not ALWAYS: a stencil test can drop fragments, so the replay would write more depth than the real pass.
  Draw d = Usual();
  d.stencilTest = true;
  d.stencilFrontAlways = false;
  d.skipStencilTest = true;
  const Decision r = Decide(d);
  CHECK(!r.Includes());
  CHECK(r.reason == Reason::StencilTest);
}

TEST(ZPass_StencilTestThatNeverRejects) {
  Draw d = Usual();
  d.stencilTest = true;
  d.skipStencilTest = true;
  CHECK(Decide(d).Includes());  // front ALWAYS, not two-sided: cannot reject
}

TEST(ZPass_TwoSidedStencilWithOneSideRejecting) {
  Draw d = Usual();
  d.stencilTest = true;
  d.stencilTwoSided = true;
  d.stencilBackAlways = false;
  d.skipStencilTest = true;
  CHECK(!Decide(d).Includes());
}

// The debug switches exist to make the replay an approximation on purpose, so a suspect draw can be ruled out. Each is
// a no-op while it is off: that is what makes it safe to leave them in the build.

TEST(ZPass_DebugSwitchesAreOffByDefault) {
  Draw d = Usual();
  d.tesselated = true;
  d.alphaToCoverage = true;
  d.alphaTest = true;
  CHECK(Decide(d).Includes());
}

TEST(ZPass_DebugSwitchesExcludeWhenOn) {
  Draw tesselated = Usual();
  tesselated.tesselated = true;
  tesselated.skipIfTesselated = true;
  CHECK(Decide(tesselated).reason == Reason::Tessellated);

  Draw a2c = Usual();
  a2c.alphaToCoverage = true;
  a2c.skipAlphaToCoverage = true;
  CHECK(Decide(a2c).reason == Reason::AlphaToCoverage);

  Draw alpha = Usual();
  alpha.alphaTest = true;
  alpha.skipAlphaTest = true;
  CHECK(Decide(alpha).reason == Reason::AlphaTest);
}

TEST(ZPass_ShaderSkipListExcludes) {
  Draw d = Usual();
  d.shaderOnSkipList = true;
  const Decision r = Decide(d);
  CHECK(!r.Includes());
  CHECK(r.reason == Reason::ShaderSkipList);
}

// --- which resolve the replay is feeding -------------------------------------------------------------------------

TEST(ZPass_FeedsTheSlotTheShaderFetches) {
  const Decision d = Feeds(PsReadingSlot(3, 0xABCD), DepthResolve(kD24S8, 0xABCD), kFormats);
  CHECK(d.Includes());
}

TEST(ZPass_FeedsA24BitFloatDepthResolveToo) {
  CHECK(Feeds(PsReadingSlot(0, 7), DepthResolve(kD24S8Float, 7), kFormats).Includes());
}

TEST(ZPass_RefusesAnyOtherFormat) {
  // A colour format, a deeper depth format, and zero: the replay is only ever right for the two 24-bit depths.
  for (const u32 f : {kD32Float, 0u, 0x6u}) {
    const Decision d = Feeds(PsReadingSlot(0, 7), DepthResolve(f, 7), kFormats);
    CHECK(!d.Includes());
    CHECK(d.reason == Reason::NotADepthFormat);
  }
}

TEST(ZPass_RefusesAKeyTheShaderDoesNotRead) {
  // The destination resolves into a slot the shader never fetches: running it early would be work for nobody.
  const Decision d = Feeds(PsReadingSlot(3, 0xAAAA), DepthResolve(kD24S8, 0xBBBB), kFormats);
  CHECK(!d.Includes());
  CHECK(d.reason == Reason::NotFetchedByShader);
}

TEST(ZPass_RefusesASlotWithoutAHeader) {
  // The shader fetches slot 3 but carries no header for it, so the pooled header cannot be trusted to name the resolve.
  Trigger t = PsReadingSlot(3, 0xABCD);
  t.texHeaderMask = 0;
  const Decision d = Feeds(t, DepthResolve(kD24S8, 0xABCD), kFormats);
  CHECK(!d.Includes());
  CHECK(d.reason == Reason::NotFetchedByShader);
}

TEST(ZPass_RefusesAboveSlotSixteen) {
  // Only the first sixteen slots are considered; a key that matches nothing reported there must not sneak in.
  Trigger t = PsReadingSlot(3, 0xABCD);
  t.textureFetchMask = 0xFFFF0000u;  // bits the mask is clamped away from
  const Decision d = Feeds(t, DepthResolve(kD24S8, 0xABCD), kFormats);
  CHECK(!d.Includes());
}

TEST(ZPass_RefusesWithoutAPixelShader) {
  Trigger t;
  t.hasPixelShader = false;
  const Decision d = Feeds(t, DepthResolve(kD24S8, 0), kFormats);
  CHECK(!d.Includes());
  CHECK(d.reason == Reason::NoPixelShader);
}

TEST(ZPass_RefusesWithoutAFeedDestination) {
  Resolve r = DepthResolve(kD24S8, 1);
  r.hasDestFetch = false;
  CHECK(Feeds(PsReadingSlot(0, 1), r, kFormats).reason == Reason::NoDestFetch);
}

TEST(ZPass_RefusesWithoutASource) {
  Resolve r = DepthResolve(kD24S8, 1);
  r.hasSource = false;
  CHECK(Feeds(PsReadingSlot(0, 1), r, kFormats).reason == Reason::NoResolveSource);
}

TEST(ZPass_ChecksTheFormatBeforeTheSlots) {
  // Ordering matters for the diagnostic only, but it is stated once here so a later edit cannot silently swap them:
  // a wrong-format resolve is never reported as "not fetched by the shader".
  const Decision d = Feeds(PsReadingSlot(0, 0), DepthResolve(kD32Float, 0), kFormats);
  CHECK(d.reason == Reason::NotADepthFormat);
}
