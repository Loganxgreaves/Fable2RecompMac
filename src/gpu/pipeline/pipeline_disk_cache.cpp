// gpu/pipeline/pipeline_disk_cache.cpp
// Copyright Rien Gupta <rgupta9@scu.edu>
// BSD 3-Clause

#include "gpu/pipeline/pipeline_disk_cache.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

#include <plume_render_interface.h>
#include <rex/cvar.h>
#include <rex/types.h>

#include "core/logging.h"
#include "platform/process.h"

// Defined in gpu/device.cpp, whose cvars live in another namespace/object; query
// the registry by name (REXCVAR_QUERY) instead of the accessor function.

namespace eot::gpu::pipeline_cache {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

fs::path CachePath() { return eot::platform::DataDir() / "cache" / "pipeline_pso.bin"; }

// State of the last save, so SaveIfDue only writes when something changed.
struct SavedState {
  u64 size = 0;
  u32 crc = 0;
  Clock::time_point at = Clock::now();
};
SavedState g_last;

u32 Crc32(const u8 *data, size_t size) {
  u32 crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < size; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b)
      crc = (crc >> 1) ^ (0xEDB88320u & (~(crc & 1) + 1));
  }
  return ~crc;
}

bool ReadAll(const fs::path &path, std::vector<u8> &out) {
  std::error_code ec;
  const auto size = fs::file_size(path, ec);
  if (ec || size == 0 || size > (1ull << 30))
    return false;
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  out.resize(static_cast<size_t>(size));
  in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size()));
  return in.good() || in.eof();
}

}  // namespace

void Load(plume::RenderDevice *device) {
  if (!device || !REXCVAR_QUERY(bool, fable2_pipeline_cache))
    return;
  const fs::path path = CachePath();
  std::vector<u8> blob;
  if (!ReadAll(path, blob)) {
    EOT_INFO("[gpu] pipeline cache: none saved yet ({}); pipelines compile during this run",
             path.string());
    return;
  }
  if (device->loadPipelineCacheData(blob.data(), blob.size())) {
    EOT_INFO("[gpu] pipeline cache: {} KB restored from {}", blob.size() / 1024, path.string());
    g_last.size = blob.size();
    g_last.crc = Crc32(blob.data(), blob.size());
  } else {
    // Another GPU, a driver change or a truncated file: plume validates the
    // header (device ID + pipelineCacheUUID) and refuses a foreign cache.
    EOT_WARN("[gpu] pipeline cache: {} is not usable on this device, ignored ({})", path.string(),
             blob.size());
  }
}

void Save(plume::RenderDevice *device) {
  if (!device || !REXCVAR_QUERY(bool, fable2_pipeline_cache))
    return;
  std::vector<u8> blob;
  if (!device->getPipelineCacheData(blob) || blob.empty())
    return;

  const u32 crc = Crc32(blob.data(), blob.size());
  const fs::path path = CachePath();
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);

  // A temp file plus a rename: a crash mid-write must not leave a half cache
  // that the next run has to throw away.
  const fs::path tmp = path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      EOT_WARN("[gpu] pipeline cache: cannot write {}", tmp.string());
      return;
    }
    out.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
    if (!out) {
      EOT_WARN("[gpu] pipeline cache: write failed for {}", tmp.string());
      return;
    }
  }
  fs::rename(tmp, path, ec);
  if (ec) {
    EOT_WARN("[gpu] pipeline cache: cannot replace {} ({})", path.string(), ec.message());
    return;
  }
  g_last.size = blob.size();
  g_last.crc = crc;
  g_last.at = Clock::now();
  EOT_INFO("[gpu] pipeline cache: {} KB saved to {}", blob.size() / 1024, path.string());
}

void SaveIfDue(plume::RenderDevice *device) {
  if (!device || !REXCVAR_QUERY(bool, fable2_pipeline_cache))
    return;
  const i32 interval = REXCVAR_QUERY(i32, fable2_pipeline_cache_save_s);
  if (interval <= 0)
    return;
  if (Clock::now() - g_last.at < std::chrono::seconds(interval))
    return;

  // getPipelineCacheData copies the whole blob, so only touch the device once
  // the interval has passed; skip the write if the content did not change.
  std::vector<u8> blob;
  if (!device->getPipelineCacheData(blob) || blob.empty()) {
    g_last.at = Clock::now();
    return;
  }
  if (blob.size() == g_last.size && Crc32(blob.data(), blob.size()) == g_last.crc) {
    g_last.at = Clock::now();
    return;
  }
  Save(device);
}

}  // namespace eot::gpu::pipeline_cache
