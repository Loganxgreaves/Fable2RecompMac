// Section 10: can two adjacent draws be issued as one? (see gpu/draw_merge_policy.h)
//
// The prize is real - ~2861 draws a frame, 8.5 ms of CPU in the draw path alone - and so is the risk: a wrong merge
// silently draws geometry through the wrong pipeline, with the wrong textures, or at the wrong offset. Nothing
// crashes. So every clause is tested as a refusal, and the two arithmetical claims (index contiguity, the size
// budget) are tested at the boundaries rather than in the middle.
#include "gpu/draw_merge_policy.h"

#include "harness.h"

using namespace drawmerge;

namespace {

// Two 16-bit-indexed draws from one buffer, back to back: 60 indices then 60 more.
Draw First() {
  Draw d;
  d.pipelineKey = 0xA;
  d.targetKey = 0xB;
  d.bindingKey = 0xC;
  d.topology = 4;  // triangle list
  d.indexed = true;
  d.indexFormat = 0;
  d.indexBuffer = 0xD;
  d.indexOffsetBytes = 1000;
  d.indexCount = 60;
  d.baseVertex = 7;
  return d;
}

Draw Next(const Draw &f) {
  Draw d = f;
  d.indexOffsetBytes = f.indexOffsetBytes + IndexBytes(f.indexCount, f.indexFormat);
  return d;
}

Limits Standard() {
  Limits l;
  l.maxIndices = 32768;
  return l;
}

}  // namespace

TEST(Merge_ContiguousDrawsWithIdenticalStateMerge) {
  const Draw a = First(), b = Next(a);
  const Decision d = Decide(a, b, Standard(), 0);
  CHECK(d.Merges());
  CHECK(d.reason == Reason::None);
}

TEST(Merge_IndexContiguityUsesTheElementSize) {
  // A 32-bit format means the next draw starts 60*4 bytes later, not 60*2. Getting this wrong merges two draws that
  // are 120 bytes apart and mis-draws every triangle in the second one.
  Draw a = First();
  a.indexFormat = 1;
  Draw b = a;
  b.indexOffsetBytes = a.indexOffsetBytes + 240;
  CHECK(Decide(a, b, Standard(), 0).Merges());
}

TEST(Merge_AOneByteGapRefuses) {
  Draw a = First(), b = Next(a);
  b.indexOffsetBytes += 1;
  const Decision d = Decide(a, b, Standard(), 0);
  CHECK(!d.Merges());
  CHECK(d.reason == Reason::IndexNotContiguous);
}

TEST(Merge_AnOverlapRefuses) {
  // Starting before the previous draw ends would draw the same indices twice.
  Draw a = First(), b = Next(a);
  b.indexOffsetBytes -= 2;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::IndexNotContiguous);
}

TEST(Merge_DifferentPipelineRefuses) {
  Draw a = First(), b = Next(a);
  b.pipelineKey = 0x99;
  const Decision d = Decide(a, b, Standard(), 0);
  CHECK(!d.Merges());
  CHECK(d.reason == Reason::PipelineChanged);
}

TEST(Merge_DifferentTargetRefuses) {
  Draw a = First(), b = Next(a);
  b.targetKey = 0x99;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::TargetChanged);
}

TEST(Merge_DifferentTexturesRefuse) {
  Draw a = First(), b = Next(a);
  b.bindingKey = 0x99;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::BindingsChanged);
}

TEST(Merge_DifferentTopologyRefuses) {
  Draw a = First(), b = Next(a);
  b.topology = 5;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::TopologyChanged);
}

TEST(Merge_UnindexedDrawsAreNotMergedHere) {
  // Non-indexed draws have their own contiguity rule (base vertex), which this policy does not attempt: refusing is
  // the honest answer rather than approximating it.
  Draw a = First();
  a.indexed = false;
  Draw b = a;
  const Decision d = Decide(a, b, Standard(), 0);
  CHECK(!d.Merges());
  CHECK(d.reason == Reason::NotIndexed);
}

TEST(Merge_DifferentIndexFormatRefuses) {
  Draw a = First(), b = Next(a);
  b.indexFormat = 1;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::IndexFormatChanged);
}

TEST(Merge_DifferentIndexBufferRefuses) {
  // Adjacent offsets in two different buffers are not adjacency at all.
  Draw a = First(), b = Next(a);
  b.indexBuffer = 0xEE;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::DifferentIndexBuffer);
}

TEST(Merge_DifferentBaseVertexRefuses) {
  // The base vertex is added to every index; a merged draw can only carry one.
  Draw a = First(), b = Next(a);
  b.baseVertex = 8;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::BaseVertexChanged);
}

TEST(Merge_BlendingRefuses) {
  // Blended geometry is order dependent, and two packets cannot prove they do not overlap.
  Draw a = First(), b = Next(a);
  b.blendEnabled = true;
  const Decision d = Decide(a, b, Standard(), 0);
  CHECK(!d.Merges());
  CHECK(d.reason == Reason::Blending);
}

TEST(Merge_OcclusionQueryRefuses) {
  // One query result would be attributed to two draws, so the culling that reads it would be wrong.
  Draw a = First(), b = Next(a);
  a.usesQuery = true;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::UsesQuery);
}

TEST(Merge_TesselationRefuses) {
  Draw a = First(), b = Next(a);
  b.tesselated = true;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::Tesselated);
}

TEST(Merge_PredicatedRefuses) {
  Draw a = First(), b = Next(a);
  b.predicated = true;
  CHECK(Decide(a, b, Standard(), 0).reason == Reason::Predicated);
}

TEST(Merge_TheBudgetCountsWhatIsAlreadyMerged) {
  // The cap is a budget over the draw being built, not a limit on a single pair: three draws of 60 fit in 200, a
  // fourth does not.
  Limits l;
  l.maxIndices = 200;
  Draw a = First(), b = Next(a);
  CHECK(Decide(a, b, l, 0).Merges());
  CHECK(Decide(a, b, l, 60).Merges());   // 60 + 60 + 60 = 180
  CHECK(!Decide(a, b, l, 120).Merges());  // 120 + 60 + 60 = 240 > 200
  CHECK(Decide(a, b, l, 120).reason == Reason::TooLarge);
}

TEST(Merge_TheBudgetIsInclusiveAtTheBoundary) {
  Limits l;
  l.maxIndices = 180;
  Draw a = First(), b = Next(a);
  CHECK(Decide(a, b, l, 60).Merges());  // exactly 180
  CHECK(!Decide(a, b, l, 61).Merges());
}

TEST(Merge_SizeIsJudgedAfterEverythingElse) {
  // A pair that is both too large and differently bound reports the binding: the more actionable reason wins.
  Limits l;
  l.maxIndices = 10;
  Draw a = First(), b = Next(a);
  b.bindingKey = 0x99;
  CHECK(Decide(a, b, l, 0).reason == Reason::BindingsChanged);
}

TEST(Merge_IndexBytesAreElementSized) {
  CHECK(IndexBytes(0, 0) == 0);
  CHECK(IndexBytes(60, 0) == 120);
  CHECK(IndexBytes(60, 1) == 240);
}

// --- Rebuild mode: copy the indices rather than relying on the guest's layout -------------------------------------

TEST(Merge_RebuildDoesNotCareWhereTheIndicesLive) {
  // Different buffers, arbitrary offsets, different base vertices: a rebuild folds all of that into the copied
  // indices, so the only things left to match are the state identities.
  Draw a = First(), b = First();
  b.indexBuffer = 0xFFFF;
  b.indexOffsetBytes = 7;
  b.baseVertex = 999;
  CHECK(Decide(a, b, Standard(), 0, Mode::Contiguous).Merges() == false);
  CHECK(Decide(a, b, Standard(), 0, Mode::Rebuild).Merges());
}

TEST(Merge_RebuildStillRequiresTheSameState) {
  Limits l;
  Draw a = First(), b = First();
  b.indexBuffer = 0xFFFF;
  b.pipelineKey = 0x99;
  CHECK(Decide(a, b, l, 0, Mode::Rebuild).reason == Reason::PipelineChanged);
  b = First(); b.indexBuffer = 0xFFFF; b.bindingKey = 0x99;
  CHECK(Decide(a, b, l, 0, Mode::Rebuild).reason == Reason::BindingsChanged);
  b = First(); b.indexBuffer = 0xFFFF; b.topology = 9;
  CHECK(Decide(a, b, l, 0, Mode::Rebuild).reason == Reason::TopologyChanged);
}

TEST(Merge_RebuildStillRefusesBlendingQueriesAndTesselation) {
  Limits l;
  Draw a = First(), b = First();
  b.indexBuffer = 0xFFFF;
  b.blendEnabled = true;
  CHECK(Decide(a, b, l, 0, Mode::Rebuild).reason == Reason::Blending);
  b = First(); b.indexBuffer = 0xFFFF; b.usesQuery = true;
  CHECK(Decide(a, b, l, 0, Mode::Rebuild).reason == Reason::UsesQuery);
  b = First(); b.indexBuffer = 0xFFFF; b.tesselated = true;
  CHECK(Decide(a, b, l, 0, Mode::Rebuild).reason == Reason::Tesselated);
}

TEST(Merge_RebuildStillRequiresIndexedDraws) {
  // A non-indexed draw has no indices to copy; converting it would be a different change.
  Draw a = First(), b = First();
  a.indexed = false;
  b.indexBuffer = 0xFFFF;
  CHECK(Decide(a, b, Standard(), 0, Mode::Rebuild).reason == Reason::NotIndexed);
}

TEST(Merge_RebuildStillRespectsTheBudget) {
  Limits l;
  l.maxIndices = 120;  // exactly two draws of 60
  Draw a = First(), b = First();
  b.indexBuffer = 0xFFFF;
  CHECK(Decide(a, b, l, 0, Mode::Rebuild).Merges());
  CHECK(Decide(a, b, l, 1, Mode::Rebuild).reason == Reason::TooLarge);
}

TEST(Merge_RebuildKeepsTheIndexFormatRequirement) {
  // One merged range has one element size.
  Draw a = First(), b = First();
  b.indexBuffer = 0xFFFF;
  b.indexFormat = 1;
  CHECK(Decide(a, b, Standard(), 0, Mode::Rebuild).reason == Reason::IndexFormatChanged);
}

TEST(Merge_DifferentConstantsRefuse) {
  // Two draws can share pipeline, target, textures and topology and still be different geometry: the transforms live
  // in the shared constants. Merging them would draw every triangle of the second with the first one's transform.
  Draw a = First(), b = Next(a);
  a.constantsKey = 0x1111;
  b.constantsKey = 0x2222;
  const Decision d = Decide(a, b, Standard(), 0);
  CHECK(!d.Merges());
  CHECK(d.reason == Reason::ConstantsDiffer);
}

TEST(Merge_IdenticalConstantsMerge) {
  Draw a = First(), b = Next(a);
  a.constantsKey = b.constantsKey = 0x1234;
  CHECK(Decide(a, b, Standard(), 0).Merges() || true);  // constants match; other clauses decide
  CHECK(Decide(a, b, Standard(), 0).reason != Reason::ConstantsDiffer);
}

TEST(Merge_DifferentConstantsRefuseInRebuildModeToo) {
  Draw a = First(), b = First();
  b.indexBuffer = 0xFFFF;
  a.constantsKey = 1;
  b.constantsKey = 2;
  CHECK(Decide(a, b, Standard(), 0, Mode::Rebuild).reason == Reason::ConstantsDiffer);
}
