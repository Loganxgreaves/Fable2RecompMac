// Should a surface twin's MSAA resolve be folded into the pass that drew it?
//
// The port keeps every multisampled guest surface as two host images: `host` (the MSAA image the scene draws into)
// and `single` (a 1x twin, because the guest samples it as an ordinary texture). Moving between them costs a
// dedicated render pass whose only work is a store-action resolve - one of the zero-draw full-screen passes that
// make the night street cost 208 passes a frame.
//
// plume patch 0012 added the tool to remove that pass: RenderFramebufferDesc::colorResolveAttachments makes the
// pass that renders into the attachment resolve it on its own store action, so the samples are reduced as the
// encoder ends and no separate pass exists.
//
// The catch is timing. Folding moves the resolve from "the guest asked for it" to "the pass ends", which is later.
// If anything samples the twin in between, it reads a texture that has not been resolved yet - a stale image, the
// class of bug that looks like flicker or an object freezing mid-animation. So the decision is a policy, not a
// setting: fold only when the resolve is provably the last thing that happens to that surface before its pass ends.
//
// This header is the decision alone, so the decision can be tested without a GPU (same seam as callback_policy.h
// and resolve_policy.h).
#pragma once

#include <cstdint>

namespace resolvefold {

enum class Verdict {
  Fold,           // declare the twin as the pass's resolve target; no separate resolve pass
  KeepSeparate,   // record the resolve as its own pass, as today
};

struct Request {
  // True when the source image is genuinely multisampled. A 1x source is a copy and takes the blit path instead;
  // folding it would open a render pass to do what a blit does for free.
  bool sourceIsMultisampled = false;
  // The resolve covers the whole destination. A partial resolve leaves valid content outside the rect that a later
  // sample would see change, so it must happen exactly when the guest asked, not at pass end.
  bool coversWholeDestination = false;
  // Nothing samples the twin between the guest's resolve request and the end of the pass that wrote the source.
  // This is the one input that cannot be known in advance, so the caller sets it from tracking, and when tracking
  // has no information the answer is false: an unfolded resolve costs a pass, a wrongly folded one costs the image.
  bool nothingSamplesTwinBeforePassEnd = false;
  // The pass that wrote the source is still open, so there is an encoder to fold into at all.
  bool sourceHadAPassToFoldInto = false;
  // The guest resolves this same destination again later in the same frame (the second resolve of a double-resolved
  // scene target). Folding the first one is pointless: the pass has not ended, and the second resolve would have to
  // be the folded one.
  bool resolvesAgainThisFrame = false;
};

// Reasons, in the order they are checked, because the first honest "no" is the one worth logging.
enum class Reason : std::uint8_t {
  None,
  NotMultisampled,
  PartialCover,
  NoOpenPass,
  TwinSampledEarlier,
  ResolvedAgainLater,
};

struct Decision {
  Verdict verdict = Verdict::KeepSeparate;
  Reason reason = Reason::None;
  bool Folds() const { return verdict == Verdict::Fold; }
};

inline const char *ReasonName(Reason r) {
  switch (r) {
    case Reason::None:                return "ok";
    case Reason::NotMultisampled:     return "source is not multisampled (blit instead)";
    case Reason::PartialCover:        return "partial resolve";
    case Reason::NoOpenPass:          return "no open pass to fold into";
    case Reason::TwinSampledEarlier:  return "twin is sampled before the pass ends";
    case Reason::ResolvedAgainLater:  return "resolved again later this frame";
  }
  return "?";
}

inline Decision Decide(const Request &r) {
  Decision d;
  if (!r.sourceIsMultisampled) {
    d.reason = Reason::NotMultisampled;
    return d;
  }
  if (!r.coversWholeDestination) {
    d.reason = Reason::PartialCover;
    return d;
  }
  if (!r.sourceHadAPassToFoldInto) {
    d.reason = Reason::NoOpenPass;
    return d;
  }
  if (!r.nothingSamplesTwinBeforePassEnd) {
    d.reason = Reason::TwinSampledEarlier;
    return d;
  }
  if (r.resolvesAgainThisFrame) {
    d.reason = Reason::ResolvedAgainLater;
    return d;
  }
  d.verdict = Verdict::Fold;
  d.reason = Reason::None;
  return d;
}

}  // namespace resolvefold
