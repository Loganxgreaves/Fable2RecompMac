// The Bevy hybrid's interchange, pass 2: one frame of scene, with the geometry bytes.
//
// Pass 1 proved the plumbing with metadata only. This adds the two things a renderer actually needs: the input
// layout (so the consumer decodes vertices without guessing) and the vertex/index bytes themselves, copied out of
// the port's mapped upload ring. See docs/BEVY-HYBRID-PLAN.md.
//
// Everything here is written once per arming, off the frame budget, from a cvar that defaults to 0.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

namespace eot::gpu {

// Resolve edges recorded while a scene dump is armed: {source surface VA, destination texture VA}. Defined in
// resolve.cpp so both the recorder and the dump see one entity (defining them in draw.cpp put them in an anonymous
// namespace, where they have internal linkage and the linker cannot find them).
extern std::vector<std::pair<u32, u32>> g_scene_resolve_edges;
extern i32 g_scene_dump_armed_for_edges;

struct SceneDumpElement {
  u32 semantic = 0;   // which semantic name: 0 POSITION, 1 NORMAL, 2 TEXCOORD, 3 BLENDINDICES, 4 BLENDWEIGHT,
                      // 5 COLOR, 6 TANGENT, 7 BINORMAL, 8 other (the name is also written as a string)
  u32 semanticIndex = 0;
  u32 format = 0;     // plume::RenderFormat value, opaque to the consumer except as an identity
  u32 slot = 0;
  u32 offset = 0;     // bytes within the vertex
  u32 location = 0;   // the attribute location the shader actually declares (varyings are re-packed per variant)
  std::string name;   // the semantic name as the port knows it
};

// One entry of the vertex pull table, plus the bytes it points at. The table is how this title feeds vertices to most
// of its draws: 96 entries of {u64 address, u32 sizeDwords, u32 endian}, read by the shader through
// SharedConstants::vertexPullTable. A consumer must copy the bytes, rewrite the address and point the table at its copy.
struct ScenePullEntry {
  u32 slot = 0;
  u32 sizeDwords = 0;
  u32 endian = 0;
  u64 blobOffset = 0, blobSize = 0;
};

struct SceneDumpDraw {
  u64 vs = 0, ps = 0;
  u64 layout = 0;
  u32 topology = 0;
  u32 vertexCount = 0;
  u32 indexCount = 0;
  // The landscape path: a tessellated patch draw's grid parameters. The vertex shader receives r0 = (patch, u, v), and
  // these two numbers say which patch range and how finely the port subdivided it. Without them a captured draw cannot
  // be told apart from an ordinary mesh draw, which is why the interior-floor question could not be answered from the
  // capture: a floor that is generated as landscape patches looks exactly like a floor that is a model.
  u32 tessSegments = 0;
  u32 tessFirstPatch = 0;
  u32 tessPatchCount = 0;
  bool indexed = false;
  bool index32 = false;
  i32 baseVertex = 0;
  u32 streamCount = 0;
  struct {
    u32 stride = 0;
    u32 vertexStrideBytes = 0;
    u64 blobOffset = 0;  // into the .bin, where this stream's bytes start
    u64 blobSize = 0;
  } streams[16];
  u64 indexBlobOffset = 0;
  u64 indexBlobSize = 0;
  // The viewport this draw rendered into. The player's pass is the one whose viewport is the frame; shadow maps,
  // reflections and mask targets are smaller. Without this an offline consumer has to guess which of ~40 passes carries
  // the camera, and guessing by matrix contents produced two degenerate false positives.
  float vportScaleX = 0, vportScaleY = 0, vportOffsetX = 0, vportOffsetY = 0;
  u64 vsConstsOffset = 0, vsConstsSize = 0;
  u64 psConstsOffset = 0, psConstsSize = 0;
  // The port's SharedConstants block as uploaded for this draw. It is fixed state the port *builds* (texture and
  // sampler indices, posScale/posOffset, booleans, loop constants), not guest data, and its defaults are not zero:
  // rendering with an all-zero block collapsed every vertex. Offline consumers must use these bytes.
  u64 sharedConstsOffset = 0, sharedConstsSize = 0;
  // Guest header addresses of the bound textures, so an offline renderer can pair each slot with a dumped image.
  u32 textureVas[16] = {};
  // The guest memory behind each bound texture. When a texture is a render target's surface, this equals the surface
  // address another draw wrote - which is the edge that turns a draw list into a pass graph. Without it, "written then
  // read" is zero for every surface and the chain from the presented image back to the draws cannot be walked.
  u32 textureBases[16] = {};
  // Vertex pull table entries for this draw (see ScenePullEntry), with their bytes in the frame blob.
  std::vector<ScenePullEntry> pull;
  // The render targets this draw wrote, so passes can be reconstructed rather than guessed.
  u32 rtColor[4] = {};
  u32 rtDepth = 0;
  // The DATA address behind the colour target, attempted by resolving the target VA as a texture. It comes back 0 for
  // every draw: a render target is a *surface*, not a texture, so GetGuestTexture does not resolve it. Kept as an
  // explicit record that the obvious bridge from a written surface to a read texture does not exist.
  u32 rtBase = 0;
  // Per-draw render state. Without it a consumer must guess, and guessing turns a frame into overlapping spaghetti:
  // Fable mixes opaque, alpha-masked, additive and depth-independent draws in one list.
  bool blendEnabled = false;
  u32 blendSrc = 0, blendDst = 0, blendOp = 0, blendSrcAlpha = 0, blendDstAlpha = 0, blendOpAlpha = 0;
  u32 colorWriteMask = 0xFF;
  u32 cullMode = 0;
  bool depthEnabled = false, depthWriteEnabled = false;
  u32 depthFunction = 0;
  u32 frontFace = 0;
  std::vector<SceneDumpElement> elements;
  u32 textureMask = 0;
  u32 textureKeys[16] = {};
};

struct SceneDumpFrame {
  u32 frame = 0;
  bool hasCamera = false;
  float camera[16] = {};
  u32 targets[4] = {};
  // Resolves performed this frame: {source surface VA, destination texture VA}. This is the edge that turns a draw list
  // into a pass graph - a draw writes the source, a later draw reads the destination - and it cannot be inferred from
  // addresses, because a render target is a surface and a sampled image is a texture.
  std::vector<std::pair<u32, u32>> resolves;
  // The console gamma ramp, as the game set it through D3DDevice_SetGammaRamp. The port applies it while presenting;
  // a consumer that draws the scene surfaces without it renders un-gamma'd, which reads as roughly a third of the
  // reference brightness. Stored in its own small binary next to the JSON (mode, then 3x256 table, then 3x128x2 PWL).
  u32 gamma_mode = 0;
  u16 gamma_table[3][256] = {};
  u16 gamma_pwl[3][128][2] = {};
  // The surface the frame was presented from. Without it a consumer must rank every surface it produced against a
  // reference image to guess which one is "the picture"; with it, there is exactly one to look at.
  u32 presented = 0;
  // Draws recorded while a shader's runtime translation had not landed yet. Their SPIR-V cannot be dumped, so the frame
  // is not worth writing: 5 vertex shaders covered 614 draws of 2040 in a measured frame and were simply absent.
  u32 missing_shader_entries = 0;
  std::vector<SceneDumpDraw> draws;
  u64 guestVsConstsOffset = 0, guestVsConstsSize = 0;  // the guest's own VS float register file
  std::vector<u8> blob;  // every draw's vertex and index bytes, back to back
};

inline const char *SemanticName(const char *name, u32 *code) {
  auto eq = [name](const char *n) {
    if (!name || !n)
      return false;
    for (size_t i = 0;; ++i) {
      if (n[i] != name[i])
        return false;
      if (!n[i])
        return true;
    }
  };
  if (eq("POSITION")) { *code = 0; return "POSITION"; }
  if (eq("NORMAL")) { *code = 1; return "NORMAL"; }
  if (eq("TEXCOORD")) { *code = 2; return "TEXCOORD"; }
  if (eq("BLENDINDICES")) { *code = 3; return "BLENDINDICES"; }
  if (eq("BLENDWEIGHT")) { *code = 4; return "BLENDWEIGHT"; }
  if (eq("COLOR")) { *code = 5; return "COLOR"; }
  if (eq("TANGENT")) { *code = 6; return "TANGENT"; }
  if (eq("BINORMAL")) { *code = 7; return "BINORMAL"; }
  *code = 8;
  return name ? name : "";
}

// Writes frame.json and frame.bin. Returns false if either cannot be opened.
inline bool WriteSceneDump(const std::string &json_path, const std::string &bin_path, const SceneDumpFrame &f) {
  // gamma.bin sits beside the JSON: 4-byte mode + table + PWL.
  {
    std::string gamma_path = json_path;
    const size_t slash = gamma_path.find_last_of('/');
    gamma_path = (slash == std::string::npos ? std::string() : gamma_path.substr(0, slash + 1)) + "gamma.bin";
    if (FILE *g = std::fopen(gamma_path.c_str(), "wb")) {
      std::fwrite(&f.gamma_mode, sizeof(f.gamma_mode), 1, g);
      std::fwrite(f.gamma_table, sizeof(f.gamma_table), 1, g);
      std::fwrite(f.gamma_pwl, sizeof(f.gamma_pwl), 1, g);
      std::fclose(g);
    }
  }
  FILE *bin = std::fopen(bin_path.c_str(), "wb");
  if (!bin)
    return false;
  if (!f.blob.empty())
    std::fwrite(f.blob.data(), 1, f.blob.size(), bin);
  std::fclose(bin);

  FILE *out = std::fopen(json_path.c_str(), "wb");
  if (!out)
    return false;
  std::fprintf(out, "{\"frame\":%u,\"hasCamera\":%s,\"camera\":[", f.frame, f.hasCamera ? "true" : "false");
  for (int i = 0; i < 16; ++i)
    std::fprintf(out, "%s%.6f", i ? "," : "", f.camera[i]);
  // One call per field group, with its own arguments: splitting a format string away from its arguments silently
  // prints whatever happened to be in the registers, which showed up as a presented surface of 0xa3a3a3a3.
  std::fprintf(out, "],\"targets\":[%u,%u,%u,%u],\"presented\":%u,\"resolves\":[",
               f.targets[0], f.targets[1], f.targets[2], f.targets[3], f.presented);
  for (size_t i = 0; i < f.resolves.size(); ++i)
    std::fprintf(out, "%s[%u,%u]", i ? "," : "", f.resolves[i].first, f.resolves[i].second);
  std::fprintf(out, "],\"bin\":\"frame.bin\",\"blobBytes\":%zu,\"guestVsConsts\":[%llu,%llu],\"draws\":[",
               f.blob.size(),
               static_cast<unsigned long long>(f.guestVsConstsOffset),
               static_cast<unsigned long long>(f.guestVsConstsSize));
  for (size_t d = 0; d < f.draws.size(); ++d) {
    const SceneDumpDraw &r = f.draws[d];
    std::fprintf(out,
                 "%s{\"vs\":\"%016llx\",\"ps\":\"%016llx\",\"layout\":\"%016llx\",\"topology\":%u,"
                 "\"vertexCount\":%u,\"indexCount\":%u,\"indexed\":%s,\"index32\":%s,\"baseVertex\":%d,"
                 "\"tessSegments\":%u,\"tessFirstPatch\":%u,\"tessPatchCount\":%u,"
                 "\"vport\":[%.4f,%.4f,%.4f,%.4f],"
                 "\"indexBlob\":[%llu,%llu],\"vsConsts\":[%llu,%llu],\"psConsts\":[%llu,%llu],"
                 "\"sharedConsts\":[%llu,%llu],\"rtColor\":[%u,%u,%u,%u],\"rtDepth\":%u,\"rtBase\":%u,"
                 "\"blend\":[%d,%u,%u,%u,%u,%u,%u,%u],\"cull\":%u,\"depth\":[%d,%d,%u],\"frontFace\":%u,"
                 "\"streams\":[",
                 d ? "," : "", static_cast<unsigned long long>(r.vs), static_cast<unsigned long long>(r.ps),
                 static_cast<unsigned long long>(r.layout), r.topology, r.vertexCount, r.indexCount,
                 r.indexed ? "true" : "false", r.index32 ? "true" : "false", r.baseVertex,
                 r.tessSegments, r.tessFirstPatch, r.tessPatchCount,
                 r.vportScaleX, r.vportScaleY, r.vportOffsetX, r.vportOffsetY,
                 static_cast<unsigned long long>(r.indexBlobOffset),
                 static_cast<unsigned long long>(r.indexBlobSize),
                 static_cast<unsigned long long>(r.vsConstsOffset),
                 static_cast<unsigned long long>(r.vsConstsSize),
                 static_cast<unsigned long long>(r.psConstsOffset),
                 static_cast<unsigned long long>(r.psConstsSize),
                 static_cast<unsigned long long>(r.sharedConstsOffset),
                 static_cast<unsigned long long>(r.sharedConstsSize),
                 r.rtColor[0], r.rtColor[1], r.rtColor[2], r.rtColor[3], r.rtDepth, r.rtBase,
                 r.blendEnabled ? 1 : 0, r.blendSrc, r.blendDst, r.blendOp, r.blendSrcAlpha, r.blendDstAlpha,
                 r.blendOpAlpha, r.colorWriteMask, r.cullMode, r.depthEnabled ? 1 : 0,
                 r.depthWriteEnabled ? 1 : 0, r.depthFunction, r.frontFace);
    for (u32 s = 0; s < r.streamCount && s < 16; ++s)
      std::fprintf(out, "%s{\"stride\":%u,\"blob\":[%llu,%llu]}", s ? "," : "", r.streams[s].vertexStrideBytes,
                   static_cast<unsigned long long>(r.streams[s].blobOffset),
                   static_cast<unsigned long long>(r.streams[s].blobSize));
    std::fprintf(out, "],\"elements\":[");
    for (size_t e = 0; e < r.elements.size(); ++e) {
      const SceneDumpElement &el = r.elements[e];
      std::fprintf(out,
                   "%s{\"semantic\":\"%s\",\"code\":%u,\"index\":%u,\"format\":%u,\"slot\":%u,\"offset\":%u,"
                   "\"location\":%u}",
                   e ? "," : "", el.name.c_str(), el.semantic, el.semanticIndex, el.format, el.slot, el.offset,
                   el.location);
    }
    std::fprintf(out, "],\"pull\":[");
    for (size_t i = 0; i < r.pull.size(); ++i)
      std::fprintf(out, "%s{\"slot\":%u,\"dwords\":%u,\"endian\":%u,\"blob\":[%llu,%llu]}", i ? "," : "",
                   r.pull[i].slot, r.pull[i].sizeDwords, r.pull[i].endian,
                   static_cast<unsigned long long>(r.pull[i].blobOffset),
                   static_cast<unsigned long long>(r.pull[i].blobSize));
    std::fprintf(out, "],\"textures\":[");
    bool first = true;
    for (u32 s = 0; s < 16; ++s) {
      if (!(r.textureMask & (1u << s)))
        continue;
      std::fprintf(out, "%s{\"slot\":%u,\"key\":%u,\"va\":%u,\"base\":%u}", first ? "" : ",", s,
                   r.textureKeys[s], r.textureVas[s], r.textureBases[s]);
      first = false;
    }
    std::fprintf(out, "]}");
  }
  std::fprintf(out, "]}\n");
  std::fclose(out);
  return true;
}

}  // namespace eot::gpu
