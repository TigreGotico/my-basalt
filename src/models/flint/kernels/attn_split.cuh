// src/models/flint/kernels/attn_split.cuh - the decode attention: attn_mma.cu launches the chunks (attn128_split.cuh), attn.cu
// has the shared kernel merge them.
#pragma once

#include "basalt/kernels/attn128_split.cuh"
#include "basalt/models/flint/kernels.hpp"

#include <cuda_runtime.h>

namespace basalt::models::flint {

using basalt::kernels::chunk_len;
using basalt::kernels::chunk_bound;
using basalt::kernels::kMaxChunks;
using basalt::kernels::kMinChunk;
using basalt::kernels::kPart;
using basalt::kernels::kv_elem;
using basalt::kernels::Split;
using basalt::kernels::split_of;

// The chunks of every row (`a.max_keys` bounds the grid) into a.scratch.
void attn_chunks(const Attn& a, int rows, cudaStream_t st);
void check_shape(const LayerShape& sh);

}  // namespace basalt::models::flint
