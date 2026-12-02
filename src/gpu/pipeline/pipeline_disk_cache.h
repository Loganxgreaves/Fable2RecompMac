// gpu/pipeline/pipeline_disk_cache.h
// Copyright Rien Gupta <rgupta9@scu.edu>
// BSD 3-Clause
//
// Keeps the translated GPU pipeline cache on disk between runs.
//
// Plume creates its VkPipelineCache empty (plume_vulkan.cpp) and exposes
// loadPipelineCacheData / getPipelineCacheData on RenderDevice, but nothing
// called them: every launch, and every new shader+state pair seen while the
// camera moves into a new view, recompiled its Metal pipeline. That showed up
// as multi-second hitches and objects missing until the build finished.
//
// The cache is device-specific (VkPipelineCacheHeaderVersionOne carries the
// vendor/device/pipelineCacheUUID), so plume rejects a blob from another GPU;
// a stale file just means "compile again", never wrong pipeline state.

#pragma once

namespace plume {
class RenderDevice;
}

namespace eot::gpu::pipeline_cache {

/// Restores the cache saved by an earlier run, if one matches this device.
/// Logs what it found; a missing or unusable file is not an error.
void Load(plume::RenderDevice *device);

/// Writes the cache out (atomically: write a temp file, then rename).
/// Cheap to call with the same content repeatedly; see SaveIfDue.
void Save(plume::RenderDevice *device);

/// Call once per frame: writes the cache when it has changed and
/// fable2_pipeline_cache_save_s seconds have passed. The game can end hard
/// (PGO profiles are written continuously for exactly that reason), so the
/// shutdown save alone would lose a session's worth of builds.
void SaveIfDue(plume::RenderDevice *device);

}  // namespace eot::gpu::pipeline_cache
