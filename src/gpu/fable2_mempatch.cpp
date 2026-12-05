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
#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>
#include <rex/logging.h>

#include "core/logging.h"
#include "heap.h"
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
      auto *mem = rex::system::kernel_memory();
      if (!runtime || !mem || !mem->virtual_membase()) {
        EOT_WARN("[patch] guest memory is not available yet");
        continue;
      }
      auto *base = mem->virtual_membase();   // host pointer for guest address 0
      const u32 needle = Swap32(search);
      const u32 replacement = Swap32(write);
      const i32 limit = REXCVAR_GET(fable2_patch_limit);

      // Scan the guest's native heap arena: everything the game allocates with the guest CRT malloc lives
      // there, it is guaranteed mapped, and it is 256 MB rather than the 512 MB of guest RAM with holes in
      // it. A flat walk of guest RAM faulted 4.6 million times; the page-table walk found no regions at all.
      u32 arena_base = 0, arena_end = 0;
      if (!lh::NativeHeapArena(&arena_base, &arena_end)) {
        EOT_WARN("[patch] native heap arena is not up yet");
        continue;
      }
      std::vector<u32> hits;
      for (u32 addr = arena_base; addr + 4 <= arena_end; addr += 4) {
        u32 value;
        std::memcpy(&value, base + addr, 4);
        if (value == needle) {
          hits.push_back(addr);
          if (limit > 0 && static_cast<i32>(hits.size()) >= limit)
            break;
        }
      }
      const u64 scanned = arena_end - arena_base;
      EOT_INFO("[patch] {} match(es) for {} (0x{:08X}) in {} MB of committed guest RAM", hits.size(),
               search, static_cast<u32>(search), scanned / (1024 * 1024));
      size_t written = 0;
      for (u32 addr : hits) {
        u32 before;
        std::memcpy(&before, base + addr, 4);
        if (before != needle)
          continue;
        std::memcpy(base + addr, &replacement, 4);
        ++written;
        if (written <= 12)
          EOT_INFO("[patch]   guest {:#010x}: {} -> {}", addr, search, write);
      }
      EOT_WARN("[patch] wrote {} site(s), {} -> {} - check the value in game, then save to persist it",
               written, search, write);
    }
  }).detach();
}

}  // namespace eot::gpu
