// Can two adjacent draws be issued as one?
//
// This is the lever the cost model points at. The port issues ~2861 draws a frame, each a full Metal draw with state
// validation, and both the CPU (`draw` 8.5 ms) and the GPU (scene pass 8.4 ms for 180 draws) pay per draw. The guest's
// command stream is what it is; the port already sorts draws into runs of similar state, so what is left is issuing
// fewer, larger draws.
//
// Two adjacent draws can become one when *nothing about them differs* and their index data is already next to each
// other in the same buffer. Every clause below is a way that "nothing differs" can be false, and each one is a
// refusal rather than an approximation: a wrong merge does not crash, it silently draws geometry with the wrong
// pipeline, the wrong textures or the wrong position, which is the worst kind of bug to find later.
//
// The order question is settled before this policy is consulted: the port's sort key already refuses to reorder draws
// whose order matters, so a merge is only ever proposed between draws the renderer has already agreed are
// interchangeable. `blendEnabled` is still refused here, because blending is the one case where "interchangeable" is
// only true if they do not overlap, and that is not knowable from two packets.
#pragma once

#include <cstdint>

using u32 = uint32_t;
using u64 = uint64_t;

namespace drawmerge {

// The state that has to match, reduced to identities the caller can compute cheaply.
struct Draw {
  u64 pipelineKey = 0;   // vertex shader, pixel shader and render state together
  u64 targetKey = 0;     // the framebuffer this draws into
  u64 bindingKey = 0;    // the texture and sampler set, plus shared constants that are not the vertex window
  u32 topology = 0;
  bool indexed = false;
  u32 indexFormat = 0;   // 0 = 16-bit, 1 = 32-bit (only compared, never interpreted)
  u64 indexBuffer = 0;   // identity of the buffer the indices live in
  u64 indexOffsetBytes = 0;
  u32 indexCount = 0;
  u32 baseVertex = 0;
  bool blendEnabled = false;
  bool usesQuery = false;   // occlusion queries are per draw; merging would attribute one result to both
  bool tesselated = false;
  bool predicated = false;  // a conditional draw cannot be combined with an unconditional one
  // Hash of the shared constants. They carry the draw's own transforms, so two draws with identical state and
  // different constants are different geometry, not a batch.
  u64 constantsKey = 0;
};

struct Limits {
  u32 maxIndices = 32768;  // stop the merged draw from becoming a giant
};

// How the merge would be carried out, which decides what has to match.
//
//   Contiguous - issue the existing index range as one longer range. The next draw's indices must already start
//                exactly where the previous one's end, in the same buffer, with the same base vertex.
//   Rebuild    - copy both draws' indices into a port-side buffer and issue one range. Costs a copy, but the index
//                data is tiny (31 KB a frame against 21 MB of vertex data), and it removes the contiguity, buffer
//                identity and base-vertex constraints entirely: a differing base vertex is folded into the copied
//                indices by adding the difference.
enum class Mode { Contiguous, Rebuild };

enum class Verdict { Merge, KeepSeparate };

enum class Reason {
  None,
  PipelineChanged,
  TargetChanged,
  BindingsChanged,
  TopologyChanged,
  NotIndexed,
  IndexFormatChanged,
  DifferentIndexBuffer,
  IndexNotContiguous,
  BaseVertexChanged,
  Blending,
  UsesQuery,
  Tesselated,
  Predicated,
  ConstantsDiffer,
  TooLarge,
};

struct Decision {
  Verdict verdict = Verdict::KeepSeparate;
  Reason reason = Reason::None;

  bool Merges() const { return verdict == Verdict::Merge; }
};

inline u64 IndexBytes(u32 count, u32 format) { return static_cast<u64>(count) * (format ? 4u : 2u); }

// `mergedIndices` is how much is already in the draw being built, so the cap is a budget rather than a per-pair test.
inline Decision Decide(const Draw &prev, const Draw &next, const Limits &limits, u32 mergedIndices,
                       Mode mode = Mode::Contiguous) {
  if (prev.pipelineKey != next.pipelineKey)
    return {Verdict::KeepSeparate, Reason::PipelineChanged};
  if (prev.targetKey != next.targetKey)
    return {Verdict::KeepSeparate, Reason::TargetChanged};
  if (prev.bindingKey != next.bindingKey)
    return {Verdict::KeepSeparate, Reason::BindingsChanged};
  if (prev.topology != next.topology)
    return {Verdict::KeepSeparate, Reason::TopologyChanged};
  if (!prev.indexed || !next.indexed)
    return {Verdict::KeepSeparate, Reason::NotIndexed};
  if (prev.indexFormat != next.indexFormat)
    return {Verdict::KeepSeparate, Reason::IndexFormatChanged};
  // A rebuild copies the indices, so where they live and what base vertex they add is the copy's business.
  if (mode == Mode::Contiguous) {
    if (prev.indexBuffer != next.indexBuffer)
      return {Verdict::KeepSeparate, Reason::DifferentIndexBuffer};
    // The next draw's indices must start exactly where this one ends: the merged draw is one index buffer view.
    if (next.indexOffsetBytes != prev.indexOffsetBytes + IndexBytes(prev.indexCount, prev.indexFormat))
      return {Verdict::KeepSeparate, Reason::IndexNotContiguous};
    if (prev.baseVertex != next.baseVertex)
      return {Verdict::KeepSeparate, Reason::BaseVertexChanged};
  }
  if (prev.constantsKey != next.constantsKey)
    return {Verdict::KeepSeparate, Reason::ConstantsDiffer};
  if (prev.blendEnabled || next.blendEnabled)
    return {Verdict::KeepSeparate, Reason::Blending};
  if (prev.usesQuery || next.usesQuery)
    return {Verdict::KeepSeparate, Reason::UsesQuery};
  if (prev.tesselated || next.tesselated)
    return {Verdict::KeepSeparate, Reason::Tesselated};
  if (prev.predicated || next.predicated)
    return {Verdict::KeepSeparate, Reason::Predicated};
  if (static_cast<u64>(mergedIndices) + prev.indexCount + next.indexCount > limits.maxIndices)
    return {Verdict::KeepSeparate, Reason::TooLarge};
  return {Verdict::Merge, Reason::None};
}

}  // namespace drawmerge
