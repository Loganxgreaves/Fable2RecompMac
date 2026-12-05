// Section 7's subject: the two bind-path shortcuts.
//
// Both of them exist to make draws cheaper and both of them can silently bind the wrong texture, which shows up as a
// wrong-looking frame rather than as a failure. So each decision is stated here as a list of the ways it can be
// wrong, and the caller only ever gets `Reuse` when every one of them has been ruled out.
//
// The rule the whole file follows: an unnecessary probe costs microseconds, a wrong reuse costs the picture.
#pragma once

#include <cstdint>

using u32 = uint32_t;
using u64 = uint64_t;

namespace bindpolicy {

// One texture slot as far as the decision is concerned. The flags are the ones that mean "this texture's contents
// can change without the guest re-pointing the slot", which is what makes a cached binding unsafe.
struct Slot {
  u32 va = 0;               // guest address the draw names for this slot
  bool resident = false;    // a host texture was resolved for it last time
  bool mayChangeContents = false;  // video plane: rewritten every frame by the guest
  bool aliasPending = false;       // a deferred alias copy has not been applied yet
  bool resolveOwned = false;       // the surface owns a resolve target that can be re-pointed
  bool lastResolve = false;        // the surface is the destination of a resolve later in the frame
};

// What the previous draw's bind produced.
struct Previous {
  bool valid = false;
  u32 mask = 0;           // which slots that draw bound
  u32 samplerPolicy = 0;  // anisotropy level the samplers were built for
  u64 generation = 0;     // the texture generation counter at the time
  Slot slots[16];
};

// What this draw is asking for. `slots` is filled in from the previous draw's textures plus the guest's current slot
// addresses, so building it is a few loads and a pointer dereference - much cheaper than the probe it replaces.
struct Now {
  u32 mask = 0;
  u32 samplerPolicy = 0;
  u64 generation = 0;
  Slot slots[16];
};

enum class Verdict {
  Reuse,  // identical binding: copy the cached indices, no probe
  Probe,  // derive the binding from the slot cache as usual
};

enum class Reason {
  None,
  NoCache,              // first draw, or the cache was invalidated
  MaskChanged,          // a different set of slots is bound
  GenerationChanged,    // a texture was created or replaced since
  SamplerPolicyChanged, // anisotropy changed: the sampler indices would differ
  TextureMoved,         // a slot names a different guest texture
  TextureNotResident,   // the slot had a host texture and no longer does
  TextureMayChange,     // video plane, pending alias, resolve-owned, or resolved later in the frame
};

struct Decision {
  Verdict verdict = Verdict::Probe;
  Reason reason = Reason::NoCache;

  bool Reuses() const { return verdict == Verdict::Reuse; }
};

inline bool IsSettled(const Slot &s) {
  return s.resident && !s.mayChangeContents && !s.aliasPending && !s.resolveOwned && !s.lastResolve;
}

inline Decision Decide(const Previous &prev, const Now &now) {
  if (!prev.valid)
    return {Verdict::Probe, Reason::NoCache};
  if (prev.mask != now.mask)
    return {Verdict::Probe, Reason::MaskChanged};
  if (prev.generation != now.generation)
    return {Verdict::Probe, Reason::GenerationChanged};
  if (prev.samplerPolicy != now.samplerPolicy)
    return {Verdict::Probe, Reason::SamplerPolicyChanged};
  // Only the slots this draw actually binds matter. A slot that is out of the mask is written null by both paths,
  // so a difference there cannot change what the shader reads.
  for (u32 slot = 0; slot < 16; ++slot) {
    if (!(now.mask & (1u << slot)))
      continue;
    const Slot &was = prev.slots[slot];
    const Slot &is = now.slots[slot];
    if (was.va != is.va)
      return {Verdict::Probe, Reason::TextureMoved};
    if (was.resident && !is.resident)
      return {Verdict::Probe, Reason::TextureNotResident};
    if (!IsSettled(is))
      return {Verdict::Probe, Reason::TextureMayChange};
  }
  return {Verdict::Reuse, Reason::None};
}

}  // namespace bindpolicy

namespace derivedepth {

// A depth twin is produced by a full render pass that copies the surface into its 1x image. When nothing has written
// the surface since that copy, the pass would rewrite identical bytes, so it can be skipped.
//
// `serial` is bumped by every write to the surface (draws, clears, resolves), which is what makes this safe: equal
// serials means the source cannot have changed, not merely that it probably has not.
struct Request {
  bool twinExists = false;
  u64 serial = 0;
  u64 twinSerial = 0;  // `serial` when the twin was last derived
};

inline bool ShouldSkip(const Request &r) { return r.twinExists && r.serial == r.twinSerial; }

}  // namespace derivedepth
