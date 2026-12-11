// gfx906_kit/quant/gguf_blocks.h - Standard GGUF binary block layouts (matching ggml/llama.cpp specification).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#endif

namespace gfx906 {
namespace gguf {

constexpr int kTypeQ4_0    = 2;
constexpr int kTypeQ8_0    = 8;
constexpr int kTypeQ4_K    = 12;
constexpr int kTypeQ5_K    = 13;
constexpr int kTypeQ6_K    = 14;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_XS  = 17;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ4_NL  = 20;
constexpr int kTypeIQ3_S   = 21;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeIQ4_XS  = 23;
constexpr int kTypeIQ1_M   = 29;
constexpr int kTypeQ2_0    = 42;

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
using Half  = __half;
using Half2 = __half2;
#else
struct Half  { uint16_t raw; };
struct Half2 { uint16_t x; uint16_t y; };
#endif

struct Q81Block   { Half2 ds; int8_t qs[32]; };
struct Q80Block   { Half d; int8_t qs[32]; };
struct Q40Block   { Half d; uint8_t qs[16]; };
struct IQ4NLBlock { Half d; uint8_t qs[16]; };
struct Q4KBlock   { Half2 dm; uint8_t scales[12]; uint8_t qs[128]; };
struct Q5KBlock   { Half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct Q6KBlock   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; Half d; };
struct IQ4XSBlock { Half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };

static_assert(sizeof(Q81Block) == 36,   "GGUF Q8_1 block size");
static_assert(sizeof(Q80Block) == 34,   "GGUF Q8_0 block size");
static_assert(sizeof(Q40Block) == 18,   "GGUF Q4_0 block size");
static_assert(sizeof(IQ4NLBlock) == 18, "GGUF IQ4_NL block size");
static_assert(sizeof(Q4KBlock) == 144,  "GGUF Q4_K block size");
static_assert(sizeof(Q5KBlock) == 176,  "GGUF Q5_K block size");
static_assert(sizeof(Q6KBlock) == 210,  "GGUF Q6_K block size");
static_assert(sizeof(IQ4XSBlock) == 136, "GGUF IQ4_XS block size");

constexpr int block_elems(int type) noexcept {
    switch (type) {
        case kTypeQ4_0:
        case kTypeQ8_0:
        case kTypeIQ4_NL:  return 32;
        case kTypeQ2_0:    return 64;
        case kTypeQ4_K:
        case kTypeQ5_K:
        case kTypeQ6_K:
        case kTypeIQ2_XXS:
        case kTypeIQ2_XS:
        case kTypeIQ2_S:
        case kTypeIQ3_XXS:
        case kTypeIQ3_S:
        case kTypeIQ4_XS:
        case kTypeIQ1_M:   return 256;
        default:           return 0;
    }
}

constexpr int block_bytes(int type) noexcept {
    switch (type) {
        case kTypeQ4_0:    return 18;
        case kTypeQ8_0:    return 34;
        case kTypeIQ4_NL:  return 18;
        case kTypeQ2_0:    return 18;
        case kTypeQ4_K:    return 144;
        case kTypeQ5_K:    return 176;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_XS:  return 74;
        case kTypeIQ2_S:   return 82;
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ3_S:   return 110;
        case kTypeIQ4_XS:  return 136;
        case kTypeIQ1_M:   return 56;
        default:           return 0;
    }
}

constexpr std::size_t row_bytes(int type, int dim) noexcept {
    const int be = block_elems(type);
    const int bb = block_bytes(type);
    return (be > 0 && bb > 0 && dim >= 0 && (dim % be) == 0)
               ? static_cast<std::size_t>(dim / be) * static_cast<std::size_t>(bb)
               : 0u;
}

}  // namespace gguf
}  // namespace gfx906
