// Section 6: the fold policy for surface-twin resolves.
//
// The claim this guards is "folding the resolve into its pass produces the same pixels, one encoder earlier". Every
// clause below is a way that claim becomes false, and a false one shows up as a stale texture rather than a crash -
// so the tests are about the refusals, not the happy path.
#include "gpu/resolve_fold_policy.h"

#include "harness.h"

using namespace resolvefold;

namespace {
Request Ideal() {
  Request r;
  r.sourceIsMultisampled = true;
  r.coversWholeDestination = true;
  r.nothingSamplesTwinBeforePassEnd = true;
  r.sourceHadAPassToFoldInto = true;
  r.resolvesAgainThisFrame = false;
  return r;
}
}  // namespace

TEST(Fold_TheIdealCaseFolds) {
  const Decision d = Decide(Ideal());
  CHECK(d.Folds());
  CHECK(d.verdict == Verdict::Fold);
  CHECK(d.reason == Reason::None);
}

// A 1x source has nothing to reduce: the caller blits instead. Folding it would open a render pass to do a copy.
TEST(Fold_NonMultisampledSourceIsRefused) {
  Request r = Ideal();
  r.sourceIsMultisampled = false;
  const Decision d = Decide(r);
  CHECK(!d.Folds());
  CHECK(d.reason == Reason::NotMultisampled);
}

// A partial resolve leaves valid content outside its rect. At pass end that content would have changed, so the
// guest's timing is the only correct one.
TEST(Fold_PartialCoverIsRefused) {
  Request r = Ideal();
  r.coversWholeDestination = false;
  const Decision d = Decide(r);
  CHECK(!d.Folds());
  CHECK(d.reason == Reason::PartialCover);
}

TEST(Fold_NoOpenPassIsRefused) {
  Request r = Ideal();
  r.sourceHadAPassToFoldInto = false;
  const Decision d = Decide(r);
  CHECK(!d.Folds());
  CHECK(d.reason == Reason::NoOpenPass);
}

// The one that would produce a stale image: something sampled the twin before the pass ended, so the resolve has to
// happen when the guest asked for it, not later.
TEST(Fold_TwinSampledBeforePassEndIsRefused) {
  Request r = Ideal();
  r.nothingSamplesTwinBeforePassEnd = false;
  const Decision d = Decide(r);
  CHECK(!d.Folds());
  CHECK(d.reason == Reason::TwinSampledEarlier);
}

// Folding the first of two resolves buys nothing: the pass has not ended, and the second resolve must be the folded
// one or neither is.
TEST(Fold_SecondResolveLaterInFrameIsRefusedForTheFirst) {
  Request r = Ideal();
  r.resolvesAgainThisFrame = true;
  const Decision d = Decide(r);
  CHECK(!d.Folds());
  CHECK(d.reason == Reason::ResolvedAgainLater);
}

// Unknown tracking must mean "do not fold". An unfolded resolve costs a pass; a wrongly folded one costs the picture,
// and the picture is the thing nobody is watching at 3am.
TEST(Fold_UnknownTrackingDefaultsToKeepingTheSeparatePass) {
  Request r;  // every field default: nothing known
  const Decision d = Decide(r);
  CHECK(!d.Folds());
  CHECK(d.reason == Reason::NotMultisampled);
  Request r2;
  r2.sourceIsMultisampled = true;
  r2.coversWholeDestination = true;
  r2.sourceHadAPassToFoldInto = true;  // but nothing seen about sampling
  const Decision d2 = Decide(r2);
  CHECK(!d2.Folds());
  CHECK(d2.reason == Reason::TwinSampledEarlier);
}

// The order of refusal is part of the interface: the first honest reason is what gets logged, and a log that says
// "no open pass" when the real problem was a partial cover sends the next person the wrong way.
TEST(Fold_RefusalOrderIsStable) {
  Request r;
  r.sourceIsMultisampled = false;
  r.coversWholeDestination = false;
  r.sourceHadAPassToFoldInto = false;
  CHECK(Decide(r).reason == Reason::NotMultisampled);

  Request r2 = Ideal();
  r2.coversWholeDestination = false;
  r2.sourceHadAPassToFoldInto = false;
  CHECK(Decide(r2).reason == Reason::PartialCover);

  Request r3 = Ideal();
  r3.sourceHadAPassToFoldInto = false;
  r3.nothingSamplesTwinBeforePassEnd = false;
  CHECK(Decide(r3).reason == Reason::NoOpenPass);
}

TEST(Fold_EveryReasonHasAName) {
  for (int i = 0; i <= static_cast<int>(Reason::ResolvedAgainLater); ++i) {
    const char *name = ReasonName(static_cast<Reason>(i));
    CHECK(name != nullptr);
    CHECK(name[0] != '\0');
  }
}
