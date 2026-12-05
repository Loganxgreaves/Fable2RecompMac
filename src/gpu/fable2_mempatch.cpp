// fable2_mempatch.cpp
// A small in-engine value patcher: scan guest RAM for a 32-bit big-endian value and replace it.
//
// The reason this exists rather than editing the save: mainsave.bin is a chunked zlib container whose
// records are awkward to rewrite safely (and a wrong rewrite costs the whole save), while the game will
// happily persist a patched value the next time it saves - game memory is the easy half, its save format is
// the hard half.
//
// Guest RAM is one contiguous host allocation, so a scan is a memchr-style pass, not a debugger attach.
//
//   echo "fable2_patch_search=12825" > cvar_now
//   echo "fable2_patch_write=250000" > cvar_now
//   echo "fable2_patch_apply=1"      > cvar_now     # bump this to run a scan
//
// Every match is reported before it is written, and nothing is written unless both values are set.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include <rex/cvar.h>
#include <rex/runtime.h>
#include <rex/logging.h>

#include "core/logging.h"
#include <rex/types.h>
#include "gpu/mempatch.h"

namespace {

REXCVAR_DEFINE_INT32(fable2_patch_search, 0, "Fable2",
                     "Value to look for in guest memory (decimal, 32-bit) when fable2_patch_apply changes");
REXCVAR_DEFINE_INT32(fable2_patch_write, 0, "Fable2",
                     "Value to write over every match of fable2_patch_search");
REXCVAR_DEFINE_INT32(fable2_patch_apply, 0, "Fable2",
                     "Bump this to run a scan. Nothing is written unless both values above are nonzero");
REXCVAR_DEFINE_INT32(fable2_patch_limit, 64, "Fable2",
                     "Maximum number of matches to patch in one scan (0 = all)");

std::atomic<bool> g_started{false};

rex::u32 Swap32(rex::u32 v) { return __builtin_bswap32(v); }

}  // namespace

using rex::i32;
using rex::u32;

namespace eot::gpu {

void Fable2MemoryPatchStart() {
  if (g_started.exchange(true))
    return;
  std::thread([] {
    i32 seen_trigger = REXCVAR_GET(fable2_patch_apply);
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      const i32 trigger = REXCVAR_GET(fable2_patch_apply);
      if (trigger == seen_trigger)
        continue;
      seen_trigger = trigger;

      const u32 search = static_cast<u32>(REXCVAR_GET(fable2_patch_search));
      const u32 write = static_cast<u32>(REXCVAR_GET(fable2_patch_write));
      if (search == 0 || write == 0) {
        EOT_WARN("[patch] need both fable2_patch_search and fable2_patch_write (got {} -> {})", search,
                 write);
        continue;
      }
      auto *runtime = rex::Runtime::instance();
      if (!runtime || !runtime->virtual_membase()) {
        EOT_WARN("[patch] guest memory is not available yet");
        continue;
      }
      auto *base = runtime->virtual_membase();
      const size_t size = 512ull * 1024 * 1024;   // guest RAM
      const u32 needle = Swap32(search);
      const u32 replacement = Swap32(write);
      const i32 limit = REXCVAR_GET(fable2_patch_limit);

      std::vector<size_t> hits;
      for (size_t i = 0; i + 4 <= size; i += 4) {
        u32 value;
        std::memcpy(&value, base + i, 4);
        if (value == needle) {
          hits.push_back(i);
          if (limit > 0 && static_cast<i32>(hits.size()) >= limit)
            break;
        }
      }
      EOT_INFO("[patch] {} match(es) for {} (0x{:08X}) in guest RAM", hits.size(), search,
               static_cast<u32>(search));
      size_t written = 0;
      for (size_t offset : hits) {
        u32 before;
        std::memcpy(&before, base + offset, 4);
        if (before != needle)
          continue;
        std::memcpy(base + offset, &replacement, 4);
        ++written;
        if (written <= 12)
          EOT_INFO("[patch]   guest {:#010x}: {} -> {}", static_cast<u32>(offset), search, write);
      }
      EOT_WARN("[patch] wrote {} site(s), {} -> {} - check the value in game, then save to persist it",
               written, search, write);
    }
  }).detach();
}

}  // namespace eot::gpu
