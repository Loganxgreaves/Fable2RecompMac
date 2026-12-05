// The emulated Xbox 360 Z pass: which draws may be replayed, and which resolve is the one being fed.
//
// Why this needs care. The console renders the scene depth-only first, so Fable II's screen shadow mask - drawn
// before the scene - reads this frame's depth. The port reproduces that by replaying the scene's draws depth-only
// ahead of order (`DepthPrerun`). The replay is only correct if the depth it produces is the depth the real pass
// would have produced, so `Includes` is a filter that must be wrong in the safe direction: leaving a draw out
// weakens the mask by one object, while taking a draw in whose depth effect it cannot reproduce makes the mask
// occlude against geometry that is not there.
//
// `Feeds` answers a narrower question - is this resolve the depth texture the trigger shader actually reads - and is
// the reason the replay happens at all. A resolve into any other slot would be run early for nothing, and a resolve
// into a pooled header can name an unrelated texture (the dog's coat composite was read back black that way).
#pragma once

#include <cstdint>

using u32 = uint32_t;

namespace zpass {

// The subset of depth comparison functions whose effect on the depth buffer the replay can reproduce.
enum class DepthFunc {
  Never,
  Less,
  Equal,
  LessEqual,
  Greater,
  NotEqual,
  GreaterEqual,
  Always,
};

struct Draw {
  bool hasRectList = false;       // a rect list is not ordinary geometry
  bool hasVertexShader = false;
  bool depthTest = false;
  bool depthWrite = false;
  DepthFunc func = DepthFunc::Never;
  bool tesselated = false;
  bool alphaToCoverage = false;
  bool alphaTest = false;         // rejects fragments, so it changes what writes depth
  bool stencilTest = false;
  bool stencilFrontAlways = true;  // the only stencil rule that never rejects a fragment
  bool stencilTwoSided = false;
  bool stencilBackAlways = true;
  bool shaderOnSkipList = false;
  // Debug switches. Off by default; each one deliberately makes the replay an approximation so a suspect draw can be
  // ruled out of the picture by hand.
  bool skipIfTesselated = false;
  bool skipAlphaToCoverage = false;
  bool skipAlphaTest = false;
  bool skipStencilTest = false;
};

enum class Verdict { Include, Exclude };

enum class Reason {
  None,
  RectList,
  NoVertexShader,
  NoDepthTest,
  NoDepthWrite,
  DepthFuncRejectsPixels,
  Tessellated,
  AlphaToCoverage,
  AlphaTest,
  StencilTest,
  ShaderSkipList,
  NoDestFetch,
  NoResolveSource,
  NoPixelShader,
  NotADepthFormat,
  NotFetchedByShader,
};

struct Decision {
  Verdict verdict = Verdict::Exclude;
  Reason reason = Reason::None;

  bool Includes() const { return verdict == Verdict::Include; }
};

inline Decision Decide(const Draw &d) {
  if (d.hasRectList)
    return {Verdict::Exclude, Reason::RectList};
  if (!d.hasVertexShader)
    return {Verdict::Exclude, Reason::NoVertexShader};
  // Depth test and depth write both enabled: with either off the draw cannot change the depth buffer the way the
  // real pass would.
  if (!d.depthTest)
    return {Verdict::Exclude, Reason::NoDepthTest};
  if (!d.depthWrite)
    return {Verdict::Exclude, Reason::NoDepthWrite};
  if (d.func != DepthFunc::LessEqual && d.func != DepthFunc::GreaterEqual && d.func != DepthFunc::Always)
    return {Verdict::Exclude, Reason::DepthFuncRejectsPixels};
  if (d.skipIfTesselated && d.tesselated)
    return {Verdict::Exclude, Reason::Tessellated};
  if (d.skipAlphaToCoverage && d.alphaToCoverage)
    return {Verdict::Exclude, Reason::AlphaToCoverage};
  if (d.skipAlphaTest && d.alphaTest)
    return {Verdict::Exclude, Reason::AlphaTest};
  if (d.skipStencilTest && d.stencilTest &&
      !(d.stencilFrontAlways && (!d.stencilTwoSided || d.stencilBackAlways)))
    return {Verdict::Exclude, Reason::StencilTest};
  if (d.shaderOnSkipList)
    return {Verdict::Exclude, Reason::ShaderSkipList};
  return {Verdict::Include, Reason::None};
}

// The trigger draw's pixel shader and the texture keys it names, and the resolve found ahead of it in the queue.
struct Trigger {
  bool hasPixelShader = false;
  u32 textureFetchMask = 0;
  u32 texHeaderMask = 0;
  u32 slotKeys[16] = {};
};

struct Resolve {
  bool hasDestFetch = false;
  bool hasSource = false;
  u32 destFormat = 0;
  u32 destKey = 0;
};

// Passed in rather than hardcoded so this header stays free of the guest's format enum: the rule under test is
// "exactly these two formats, nothing else", which does not need the real numeric values.
struct DepthFormats {
  u32 d24s8 = 0;
  u32 d24s8float = 0;
};

inline Decision Feeds(const Trigger &t, const Resolve &r, const DepthFormats &f) {
  if (!r.hasDestFetch)
    return {Verdict::Exclude, Reason::NoDestFetch};
  if (!r.hasSource)
    return {Verdict::Exclude, Reason::NoResolveSource};
  if (!t.hasPixelShader)
    return {Verdict::Exclude, Reason::NoPixelShader};
  if (r.destFormat != f.d24s8 && r.destFormat != f.d24s8float)
    return {Verdict::Exclude, Reason::NotADepthFormat};
  // A slot only counts if the shader both fetches it and carries a header for it, and that header names this very
  // destination. Other slots keep stale pooled headers that can name an unrelated texture.
  //
  // The `0xFFFF` is belt and braces: the loop below only ever looks at slots 0-15, so mutating it away changes no
  // behaviour and no test fails (verified by mutation). It stays because it states the intent at the point where the
  // masks meet, but the loop bound is what actually enforces it.
  const u32 used = t.textureFetchMask & t.texHeaderMask & 0xFFFFu;
  for (u32 slot = 0; slot < 16; ++slot)
    if ((used & (1u << slot)) && t.slotKeys[slot] == r.destKey)
      return {Verdict::Include, Reason::None};
  return {Verdict::Exclude, Reason::NotFetchedByShader};
}

}  // namespace zpass
