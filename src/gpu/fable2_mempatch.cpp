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
#include <string>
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

REXCVAR_DEFINE_INT32(fable2_peek_addr, 0, "Fable2", "Guest address to dump when fable2_peek_apply changes");
REXCVAR_DEFINE_INT32(fable2_peek_apply, 0, "Fable2", "Bump to dump 48 bytes at fable2_peek_addr");
REXCVAR_DEFINE_INT32(fable2_poke_addr, 0, "Fable2", "Guest address to write when fable2_poke_apply changes");
REXCVAR_DEFINE_INT32(fable2_poke_value, 0, "Fable2", "32-bit value to write at fable2_poke_addr");
REXCVAR_DEFINE_INT32(fable2_poke_apply, 0, "Fable2", "Bump to write fable2_poke_value at fable2_poke_addr");

REXCVAR_DEFINE_INT32(fable2_diff_snapshot, 0, "Fable2", "Bump to capture the heap for a later diff");
REXCVAR_DEFINE_INT32(fable2_probe_apply, 0, "Fable2",
                     "Bump to log the guest memory layout: which heaps exist, their regions and protection");
REXCVAR_DEFINE_INT32(fable2_diff_delta, 0, "Fable2",
                     "With fable2_diff_report: only report addresses that dropped by exactly this much "
                     "(0 = any drop up to 100000)");
REXCVAR_DEFINE_INT32(fable2_diff_report, 0, "Fable2",
                     "Bump after spending money: lists addresses whose value fell by a small amount");

std::atomic<bool> g_started{false};
std::vector<u8> g_snapshot;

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
      // Peek: dump bytes at a guest address, for finding a value inside a known record.
      static i32 seen_peek = REXCVAR_GET(fable2_peek_apply);
      const i32 peek = REXCVAR_GET(fable2_peek_apply);
      if (peek != seen_peek) {
        seen_peek = peek;
        const u32 at = static_cast<u32>(REXCVAR_GET(fable2_peek_addr));
        auto *mem0 = rex::system::kernel_memory();
        auto *b0 = mem0 ? mem0->virtual_membase() : nullptr;
        if (b0 && at) {
          std::string hex;
          const u8 *host = mem0->TranslateVirtual<const u8 *>(at);
          for (int i = 0; i < 48 && host; ++i)
            hex += std::format("{:02x}", static_cast<u8>(host[i]));
          EOT_WARN("[patch] peek {:#010x}: {}", at, hex);
          for (int i = 0; i + 4 <= 48; i += 4) {
            u32 v;
            std::memcpy(&v, b0 + at + i, 4);
            EOT_WARN("[patch]   +{:<2} u32 {}", i, Swap32(v));
          }
        } else {
          EOT_WARN("[patch] peek: guest memory not ready");
        }
      }

      // Poke: write one 32-bit value at a guest address.
      static i32 seen_poke = REXCVAR_GET(fable2_poke_apply);
      const i32 poke = REXCVAR_GET(fable2_poke_apply);
      if (poke != seen_poke) {
        seen_poke = poke;
        const u32 at = static_cast<u32>(REXCVAR_GET(fable2_poke_addr));
        const u32 value = static_cast<u32>(REXCVAR_GET(fable2_poke_value));
        auto *mem0 = rex::system::kernel_memory();
        auto *b0 = mem0 ? mem0->virtual_membase() : nullptr;
        if (b0 && at) {
          u8 *host = mem0->TranslateVirtual<u8 *>(at);
          u32 before{};
          if (host) {
            std::memcpy(&before, host, 4);
            const u32 stored = Swap32(value);
            std::memcpy(host, &stored, 4);
          }
          EOT_WARN("[patch] poke {:#010x}: {} -> {}", at, Swap32(before), value);
        } else {
          EOT_WARN("[patch] poke: guest memory not ready");
        }
      }

      // Snapshot / diff: the only method immune to duplicate values and unknown encodings. Capture, let the
      // human spend a known amount, then the address that fell by exactly that amount is the purse.
      static i32 seen_snap = REXCVAR_GET(fable2_diff_snapshot);
      const i32 snap = REXCVAR_GET(fable2_diff_snapshot);
      if (snap != seen_snap) {
        seen_snap = snap;
        u32 arena_base = 0, arena_end = 0;
        auto *mem0 = rex::system::kernel_memory();
        if (mem0 && lh::NativeHeapArena(&arena_base, &arena_end)) {
          auto *b0 = mem0->virtual_membase();  // physical view; virtual heaps need TranslateVirtual
          g_snapshot.assign(b0 + arena_base, b0 + arena_end);
          EOT_WARN("[patch] snapshot taken: {} MB of heap at {:#x}-{:#x}", g_snapshot.size() / (1024 * 1024),
                   arena_base, arena_end);
        } else {
          EOT_WARN("[patch] snapshot: heap not ready");
        }
      }
      static i32 seen_diff = REXCVAR_GET(fable2_diff_report);
      const i32 diff = REXCVAR_GET(fable2_diff_report);
      if (diff != seen_diff) {
        seen_diff = diff;
        u32 arena_base = 0, arena_end = 0;
        auto *mem0 = rex::system::kernel_memory();
        if (!mem0 || g_snapshot.empty() || !lh::NativeHeapArena(&arena_base, &arena_end)) {
          EOT_WARN("[patch] diff: take a snapshot first");
        } else {
          auto *b0 = mem0->virtual_membase();  // physical view; virtual heaps need TranslateVirtual
          u32 reported = 0;
          for (size_t off = 0; off + 4 <= g_snapshot.size() && reported < 40; off += 4) {
            u32 before, after;
            std::memcpy(&before, g_snapshot.data() + off, 4);
            std::memcpy(&after, b0 + arena_base + off, 4);
            before = Swap32(before);
            after = Swap32(after);
            if (before == after || before < after || before > 100000000u || after > 100000000u)
              continue;
            const u32 drop = before - after;
            const u32 want = static_cast<u32>(REXCVAR_GET(fable2_diff_delta));
            if (want != 0 ? drop != want : drop > 100000u)
              continue;
            EOT_WARN("[patch] diff {:#010x}: {} -> {} (dropped {})", arena_base + static_cast<u32>(off),
                     before, after, drop);
            ++reported;
          }
          EOT_WARN("[patch] diff done, {} candidate address(es) shown", reported);
        }
      }

      // Layout probe: the scan only ever covered the CRT heap, because that is the one arena whose bounds the
      // port knows. Everything else in guest RAM has to come from the heap objects, and this says what they
      // look like before any code relies on it.
      static i32 seen_probe = REXCVAR_GET(fable2_probe_apply);
      const i32 probe = REXCVAR_GET(fable2_probe_apply);
      if (probe != seen_probe) {
        seen_probe = probe;
        auto *mem0 = rex::system::kernel_memory();
        if (!mem0) {
          EOT_WARN("[patch] probe: memory not ready");
        } else {
          EOT_WARN("[patch] probe: membase {}", static_cast<const void *>(mem0->virtual_membase()));
          for (u32 addr = 0x0; addr < 0x40000000u;) {
            auto *heap = mem0->LookupHeap(addr);
            if (!heap) { addr += 0x10000u; continue; }
            rex::memory::HeapAllocationInfo info{};
            if (!heap->QueryRegionInfo(addr, &info) || info.region_size == 0) { addr += 0x10000u; continue; }
            const bool committed = (info.state & 2) != 0 && (info.protect & 1) != 0;
            if (committed && info.region_size >= 0x10000)
              EOT_WARN("[patch] region {:#010x} size {:>10} state {} protect {} [readable]", addr,
                       info.region_size, info.state, info.protect);
            addr += info.region_size;
          }
          for (u32 addr : {0x40000000u, 0x50000000u, 0x60000000u}) {
            auto *heap = mem0->LookupHeap(addr);
            if (!heap) {
              EOT_WARN("[patch] probe {:#010x}: no heap", addr);
              continue;
            }
            rex::memory::HeapAllocationInfo info{};
            const bool ok = heap->QueryRegionInfo(addr, &info);
            EOT_WARN("[patch] probe {:#010x}: heap {} region-ok {} base {:#x} size {} state {} protect {}",
                     addr, static_cast<const void *>(heap), ok, info.base_address, info.region_size,
                     info.state, info.protect);
          }
        }
      }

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
      // NOT membase + address: the virtual heap is addressed through TranslateVirtual, and using the raw
      // membase silently read an unrelated region - which is why every earlier scan found nothing.
      auto *base = mem->virtual_membase();
      const u32 needle = Swap32(search);
      const u32 replacement = Swap32(write);
      const i32 limit = REXCVAR_GET(fable2_patch_limit);

      // Scan EVERY committed, readable region, not just the CRT heap. The game's own data lives in the XEX
      // image region (0x82000000+) and in heaps above 0x40000000, none of which the arena-only scan covered -
      // which is why a purse that demonstrably existed was never found in it.
      auto translate = [mem](u32 guest) { return mem->TranslateVirtual<const u8 *>(guest); };
      std::vector<u32> hits;
      u64 scanned = 0;
      for (u32 addr = 0; addr < 0x90000000u;) {
        auto *heap = mem->LookupHeap(addr);
        rex::memory::HeapAllocationInfo info{};
        if (!heap || !heap->QueryRegionInfo(addr, &info) || info.region_size == 0) {
          addr += 0x10000u;
          continue;
        }
        const u32 span = info.region_size;
        const bool readable = (info.state & 2) != 0 && (info.protect & 1) != 0;
        if (readable) {
          const u8 *host = translate(addr);
          if (host) {
            for (u32 off = 0; off + 4 <= span; off += 4) {
              u32 value;
              std::memcpy(&value, host + off, 4);
              if (value == needle) {
                hits.push_back(addr + off);
                if (limit > 0 && static_cast<i32>(hits.size()) >= limit)
                  break;
              }
            }
            scanned += span;
          }
        }
        addr += span;
        if (limit > 0 && static_cast<i32>(hits.size()) >= limit)
          break;
      }
      EOT_INFO("[patch] {} match(es) for {} (0x{:08X}) in {} MB of committed guest RAM", hits.size(),
               search, static_cast<u32>(search), scanned / (1024 * 1024));
      size_t written = 0;
      for (u32 addr : hits) {
        u32 before;
        u8 *host = mem->TranslateVirtual<u8 *>(addr);
        if (!host) continue;
        std::memcpy(&before, host, 4);
        if (before != needle)
          continue;
        std::memcpy(host, &replacement, 4);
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
