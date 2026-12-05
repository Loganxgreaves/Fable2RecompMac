/**
 * @file        src/heap.h
 *
 * @brief       Native heap interface for guest virtual memory.
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>

namespace lh {

// Initialize the native dlmalloc heap over guest virtual memory.
// Must be called after rex::Runtime::Setup() and before game module launch.
bool InitNativeHeap();

// The guest's native heap arena (guest addresses). Everything the game allocates with the guest CRT malloc
// lives in here, so it is the one region worth scanning for a value like the player's gold, and it is
// guaranteed mapped - unlike a flat walk of guest RAM, which faults on the gaps.
bool NativeHeapArena(uint32_t* base, uint32_t* end);

}  // namespace lh
