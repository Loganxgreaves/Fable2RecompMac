// Fable 2: stand-ins for Edge of Time's aspect ratio and movie patches.

#include "gpu/patches/aspect_ratio.h"

#include "gpu/settings.h"

#include <cstdlib>
#include <string>

namespace eot::gpu {

// Reads eot_aspect_ratio, which was declared and then never parsed: the display's bars could not be
// removed with any setting because this function always answered 16:9.
//
// "auto" (or empty, or "fill") means fill the display: on a 16:10 panel that removes the letterbox
// bars entirely at the cost of a slight horizontal squeeze, which is what the Game Boy-style
// "preserve the frame" setting trades against. A "W:H" value or a plain number pins an exact ratio.
// 0 is returned for "auto" and the caller fits to the swap chain instead of a ratio.
float ConfiguredAspectRatio() {
  const std::string text = Settings::AspectRatio();
  if (text.empty() || text == "auto" || text == "fill" || text == "0")
    return 0.0f;
  const size_t colon = text.find(':');
  if (colon != std::string::npos) {
    const float w = std::strtof(text.substr(0, colon).c_str(), nullptr);
    const float h = std::strtof(text.substr(colon + 1).c_str(), nullptr);
    if (w > 0.0f && h > 0.0f)
      return w / h;
    return 0.0f;
  }
  const float ratio = std::strtof(text.c_str(), nullptr);
  return ratio > 0.0f ? ratio : 0.0f;
}
void ApplyAspectRatio() {}
bool TakeMovieDrawnFlag() { return false; }
bool TakeMovieResolveSkip() { return false; }

}  // namespace eot::gpu
