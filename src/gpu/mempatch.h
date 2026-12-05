// gpu/mempatch.h
// In-engine guest-memory value patcher; see fable2_mempatch.cpp.
#pragma once

namespace eot::gpu {
// Starts the watcher thread that runs a scan whenever fable2_patch_apply changes. Safe to call repeatedly.
void Fable2MemoryPatchStart();
}  // namespace eot::gpu
