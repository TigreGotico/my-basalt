// src/models/nemotronh/drafter.hpp - the DFlash 2 block drafter of a nemotronh pack (meta.dflash2, optional) on the card
// beside the model.
//
// Its context: the residual after each of the model's tapped layers, per row, side by side, projected (fc), normed
// (hidden_norm) and, per drafter layer, keyed and valued into that layer's ring at the row's position. Every row the model
// reads is committed; a rejected draft's row sits at a position the next block writes before it attends.
// A draft: one block at positions pos .. pos + B - 1, the anchor (the token at pos) then the mask token, each the model's
// embedding row; the drafter's causal layers (spec/dflash2_block.hpp, the products here on the window gemm, the release's
// BF16); rows 1 .. B - 1 normed and scored by the model's head; the selector's walk through each row's best candidates
// picks the drafts, each with its chance.  The model checks every draft: drafts change only the speed.
#pragma once

#include "basalt/kernels/window_gemm.hpp"
#include "basalt/spec/draft_ring.hpp"
#include "models/nemotronh/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

class NemotronModel;

class Drafter {
public:
    Drafter() = default;
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;
    bool open(const NemotronModel& model, std::string& err);

    int block() const { return d_->block; }
    int64_t window() const { return d_->window; }
    /// The tap of model layer `l`, -1 when the drafter does not read it.
    int tap_of(int l) const;
    /// `n` residual rows x [n][E] of tap `j` into rows row .. row + n - 1 of the context not yet committed.
    void tap(int j, const float* x, int row, int n, cudaStream_t s);
    /// The tapped rows 0 .. n - 1, at positions pos .. pos + n - 1, into the rings.
    void commit(int64_t pos, int n, cudaStream_t s);
    void reset() { ring_.reset(0); }
    /// Whether the rings hold what a block at `pos` attends to.
    bool ready(int64_t pos) const { return pos >= 1 && pos - 1 >= ring_.from && pos <= ring_.end; }

    /// The block's input embeddings [B][E], for the caller to fill.
    float* input() const { return x_; }
    /// The block at `pos` over input(): its rows 1 .. B - 1 normed, [B - 1][E] fp32, for the model's head.
    const float* rows(int64_t pos, cudaStream_t s);
    /// The head's logits of those rows, [B - 1][vocab], for the caller to fill.
    float* logits() const { return logits_; }
    /// The drafts from logits(), after `anchor`; ids() and conf() hold them once `s` is synchronized.
    void pick(int32_t anchor, cudaStream_t s);
    const int32_t* ids() const { return h_ids_; }
    const float* conf() const { return h_conf_; }

private:
    struct Ops;
    const float* vec(int l, const char* name) const;
    /// A product's matrix `dflash2.<name>.weight`: its bytes, type and (NVFP4) scale.
    struct Weight {
        const uint8_t* w;
        const float* scale;
        kernels::wgemm::Format fmt;
    };
    Weight weight(const std::string& name) const;
    Weight mat(int l, const char* name) const { return weight("blk." + std::to_string(l) + "." + name); }

    const NemotronModel* model_ = nullptr;
    const DraftGeometry* d_ = nullptr;
    int E_ = 0, vocab_ = 0;
    spec::DraftRing ring_;
    std::vector<uint16_t*> dk_, dv_;   // [layer] fp16 [cells][n_kv][hd]
    std::vector<void*> blocks_, pinned_;
    kernels::wgemm::Workspace ws_;
    // the context rows
    uint16_t* taps_ = nullptr;         // [tap][window][E] bf16
    uint16_t* cat_ = nullptr;          // [chunk][taps E] bf16: a chunk's taps side by side
    float* feat_ = nullptr;            // [chunk][E]: fc's rows
    float *ck_ = nullptr, *cv_ = nullptr;   // [chunk][n_kv hd]
    int32_t* cpos_ = nullptr;          // [chunk][3]
    // a block
    float *x_ = nullptr, *xn_ = nullptr, *dyn_ = nullptr, *bh_ = nullptr, *bq_ = nullptr, *bk_ = nullptr, *bv_ = nullptr;
    float *bqo_ = nullptr, *battn_ = nullptr, *bao_ = nullptr, *tmp_ = nullptr, *gate_ = nullptr, *up_ = nullptr;
    void *act_ = nullptr, *hbuf_ = nullptr;
    int32_t* bpos_ = nullptr;
    int32_t* tok_ = nullptr;           // [B]: the anchor, then the mask ids
    float *logits_ = nullptr, *sel_ = nullptr, *lp_ = nullptr, *lp_scratch_ = nullptr, *confd_ = nullptr;
    int32_t* idsd_ = nullptr;
    int64_t cells_ = 0;
    // pinned
    int32_t* h_ids_ = nullptr;
    float* h_conf_ = nullptr;
};

}  // namespace basalt::models::nemotronh
