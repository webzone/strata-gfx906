// gfx906_kit/gfx906_v4.cuh - Umbrella header for wave64 v4 weight layout, repack, MMVQ, and Q8V prefill GEMM.
#pragma once

#include "version.h"
#include "quant/gguf_blocks.h"
#include "quant/v4_layout.h"
#include "quant/gguf_q8_fast.cuh"
#include "quant/v4_repack.cuh"
#include "quant/v4_mmvq.cuh"
#include "quant/gguf_gemm_q8v.cuh"
