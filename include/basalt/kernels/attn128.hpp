// include/basalt/kernels/attn128.hpp - attention over heads 128 wide on the fp16 tensor cores (flint, nemotronh): a prompt's
// rows against every key before them, and a decode window's rows in chunks of their keys. The queries are fp32, the
// caches fp16; scores q . k / sqrt(128). Queries and probabilities are rounded to fp16, the sums are fp32.
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

constexpr int kAttn128Head = 128;
constexpr int kAttn128MaxHeads = 32;   ///< query heads a layer may have
constexpr int kAttn128MaxGroup = 16;   ///< query heads per key/value head (a power of 2)

/// Whether these kernels take `n_head` query heads over `n_kv` key/value heads.
bool attn128_heads_ok(int n_head, int n_kv);

/// One conversation's fp16 caches of a layer, position p in cell p % cap (a window layer's ring; a full layer's cap is its
/// context, so the cell is the position); `cs` bytes from one cell to the next in both (a conversation's caches lie in one
/// range, a position's cells side by side: core::PooledKv::add_cells).
struct Attn128Kv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
    int64_t cs = 0;
};
/// The caches of the rows of one call: segment i's rows (at.row0[i]..) take c[i]'s; at.n = 0: every row takes c[0].
struct Attn128Segs {
    WindowSegs at;
    Attn128Kv c[kWindowSegsMax];
};

/// The query heads of a layer and its sliding window (a position sees the last `window`; 0: every position).
struct Attn128Shape {
    int n_head = 0, n_kv = 0, window = 0;
};

/// `rows` consecutive positions pos0.. of one conversation, each over the positions up to its own. With `sinks` [n_head],
/// the softmax has one more key per head whose score is the head's sink and whose value is zero. The key tiles sit on a
/// fixed grid of positions, so a row's result does not depend on the call's other rows.
struct Attn128Prompt {
    const float* q = nullptr;        ///< [rows][n_head][128]
    int64_t pos0 = 0;
    const float* sinks = nullptr;
    Attn128Shape sh;
    Attn128Kv kv;
    float* out = nullptr;            ///< [rows][n_head][128]
};
void attn128_prompt(const Attn128Prompt& a, int rows, void* stream);

/// Rows at their own positions `pos`, each row's keys split in chunks by its own key count, each chunk a block: its
/// unnormalized output, max and sum into scratch (attn128_split.cuh), for a merge kernel. `max_keys` bounds every row's
/// key count (the launch's grid).
void attn128_chunks(const float* q, const int32_t* pos, const Attn128Shape& sh, const Attn128Segs& kv, int64_t max_keys,
                    float* scratch, int rows, void* stream);

/// The floats of attn128_chunks' scratch for `rows` rows.
size_t attn128_scratch_floats(int rows, int n_head);

/// What attn128_merge reads and writes: each row's chunks merged in chunk order, with `sinks` as Attn128Prompt's. The
/// rows' outputs [rows][n_head][128] go to `out` in fp32 or, with `out` null, to `bf16`.
struct Attn128Merge {
    const int32_t* pos = nullptr;
    const float* sinks = nullptr;
    Attn128Shape sh;
    const float* scratch = nullptr;
    float* out = nullptr;
    uint16_t* bf16 = nullptr;
};
void attn128_merge(const Attn128Merge& m, int rows, void* stream);

}  // namespace basalt::kernels
