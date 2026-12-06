// gfx906_kit/core/arch.h - Host-safe architecture detection and GCN5 (gfx906) silicon constants.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace gfx906 {

constexpr int kPhysicalWaveSize = 64;
constexpr int kLogicalWaveSize  = 32;
constexpr std::size_t kLdsBytesPerCU = 64u * 1024u;

// Exact runtime architecture match for "gfx906" (including feature suffixes like "gfx906:sramecc+:xnack-").
// Safe to call from pure host C++ without HIP headers. Never use HSA_OVERRIDE_GFX_VERSION.
inline bool is_gfx906_arch(const char* gcn_arch_name) noexcept {
    if (gcn_arch_name == nullptr) return false;
    return std::strncmp(gcn_arch_name, "gfx906", 6) == 0 &&
           (gcn_arch_name[6] == '\0' || gcn_arch_name[6] == ':');
}

// Round a requested launch thread count up to a physical wave64 multiple, clamped to [64, max_threads].
constexpr unsigned align_wave64_threads(unsigned n, unsigned max_threads = 512u) noexcept {
    const unsigned rounded = (n + 63u) & ~63u;
    const unsigned floored = rounded < 64u ? 64u : rounded;
    return floored > max_threads ? max_threads : floored;
}

}  // namespace gfx906
