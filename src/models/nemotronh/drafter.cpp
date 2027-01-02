// src/models/nemotronh/drafter.cpp - the drafter's context and its block pass (drafter.hpp).
#include "models/nemotronh/drafter.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/nemotronh/model.hpp"

#include <algorithm>

namespace basalt::models::nemotronh {

namespace wg = kernels::wgemm;

namespace {

constexpr int kChunk = 64;       // context rows a commit takes at once
constexpr int kDraftMax = 8;     // a block's rows at most (the session's window)

spec::dflash2::Shape shape_of(const DraftGeometry& d, int E) {
    spec::dflash2::Shape sh;
    sh.H = E;
    sh.n_head = d.n_head;
    sh.n_kv = d.n_kv;
    sh.head_dim = d.head_dim;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * (int64_t) E / d.conv_group;
    sh.window = d.window;
    sh.eps = d.eps;
    sh.causal = d.causal;
    sh.rope = spec::dflash2::block_rope(d.head_dim, d.rope_theta);
    return sh;
}

// rows' positions pos .. pos + n - 1 as [n][3] in `dev`; from pageable memory, which the copy takes before it returns
void positions(int32_t* dev, int n, int64_t pos, cudaStream_t s) {
    int32_t h[kChunk * 3];
    for (int t = 0; t < n; ++t) h[t * 3] = h[t * 3 + 1] = h[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(dev, h, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

}  // namespace

// spec/dflash2_block.hpp's products on the window gemm, the weights as the pack holds them (BF16, Q8 or NVFP4 planes).
struct Drafter::Ops {
    Drafter& d;
    cudaStream_t s;
    const int E = d.E_, Q = d.d_->n_head * d.d_->head_dim, K = d.d_->n_kv * d.d_->head_dim, F = d.d_->ff;
    const int64_t dyn = 4 * (int64_t) E / d.d_->conv_group;

    spec::dflash2::LayerVecs layer(int l) const {
        return {d.vec(l, "attn_norm.weight"),   d.vec(l, "post_attention_norm.weight"), d.vec(l, "attn_q_norm.weight"),
                d.vec(l, "attn_k_norm.weight"), d.vec(l, "attn_conv.base"),             d.vec(l, "ffn_conv.base")};
    }
    int ff() const { return F; }
    const void* norm(spec::dflash2::Kind, int, const float* x, const float* w, int R) {
        wg::norm_pack(x, w, d.d_->eps, E, R, d.act_, d.xn_, s);
        return d.act_;
    }
    const void* act(spec::dflash2::Kind k, int, const float* x, int width, int R) {
        if (k == spec::dflash2::Kind::Down) return d.hbuf_;   // swiglu left its rows there
        wg::pack(x, width, width, R, d.act_, s);
        return d.act_;
    }
    // one product's matrix: its weight, rows and output
    struct Out {
        Weight w;
        int64_t rows;
        float* y;
    };
    static Out out(const Weight& w, int64_t rows, float* y) { return {w, rows, y}; }
    static wg::Call call(int width, std::initializer_list<Out> m) {   // one format a call (Drafter::open checked it)
        wg::Call c;
        c.fmt = m.begin()->w.fmt;
        c.K = width;
        c.n = 0;
        for (const Out& o : m) c.m[c.n++] = {o.w.w, o.rows, o.w.scale, o.y, o.rows};
        return c;
    }
    void run(int width, const void* a, int R, std::initializer_list<Out> m) { wg::gemm(call(width, m), a, R, d.ws_, s); }
    void prod(spec::dflash2::Kind k, int l, const void* a, float* y, int R) {
        using spec::dflash2::Kind;
        if (k == Kind::ConvA || k == Kind::ConvF)
            run(E, a, R, {out(d.mat(l, k == Kind::ConvA ? "attn_conv" : "ffn_conv"), dyn, y)});
        else if (k == Kind::O)
            run(Q, a, R, {out(d.mat(l, "attn_output"), E, y)});
        else
            run(F, a, R, {out(d.mat(l, "ffn_down"), E, y)});
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        run(E, a, R, {out(d.mat(l, "attn_q"), Q, q), out(d.mat(l, "attn_k"), K, k), out(d.mat(l, "attn_v"), K, v)});
    }
    void swiglu(int l, const float*, const void* a, float*, int R) {
        run(E, a, R, {out(d.mat(l, "ffn_gate"), F, d.gate_), out(d.mat(l, "ffn_up"), F, d.up_)});
        kernels::swiglu_bf16(d.gate_, d.up_, d.hbuf_, R, F, F, s);
    }
    void kv(int l, const void* a, float* k, float* v, int n) {
        run(E, a, n, {out(d.mat(l, "attn_k"), K, k), out(d.mat(l, "attn_v"), K, v)});
    }
};

Drafter::~Drafter() {
    for (void* p : blocks_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

const float* Drafter::vec(int l, const char* name) const {
    return static_cast<const float*>(model_->tensor("dflash2.blk." + std::to_string(l) + "." + name)->ptr);
}

Drafter::Weight Drafter::weight(const std::string& name) const {
    const DevTensor* t = model_->tensor("dflash2." + name + ".weight");
    const DevTensor* scale = t->type == kNvfp4Planes ? model_->tensor("dflash2." + name + ".scale") : nullptr;
    return {static_cast<const uint8_t*>(t->ptr), scale ? static_cast<const float*>(scale->ptr) : nullptr,
            t->type == kNvfp4Planes ? wg::Format::Nvfp4 : t->type == kQ8Planes ? wg::Format::Q8 : wg::Format::Bf16};
}

bool Drafter::open(const NemotronModel& model, std::string& err) {
    model_ = &model;
    d_ = &model.geo().draft;
    E_ = model.geo().n_embd;
    vocab_ = model.geo().n_vocab;
    const DraftGeometry& d = *d_;
    const size_t E = (size_t) E_, B = (size_t) d.block, T = d.taps.size(), L = (size_t) d.n_layers;
    const size_t Q = (size_t) d.n_head * d.head_dim, K = (size_t) d.n_kv * d.head_dim, F = (size_t) d.ff;
    if (d.block > kDraftMax || (int) T < 1) {
        err = "nemotronh: a drafter block of " + std::to_string(d.block) + " rows; at most " + std::to_string(kDraftMax);
        return false;
    }
    cells_ = d.window + kChunk;
    ring_.cells = cells_;
    auto dev = [&]<typename P>(P*& q, size_t bytes) {
        void* v = nullptr;
        if (!err.empty()) return;
        if (cudaMalloc(&v, std::max<size_t>(bytes, 4)) != cudaSuccess) {
            cudaGetLastError();
            err = "nemotronh: out of device memory for the drafter";
            return;
        }
        blocks_.push_back(v);
        q = static_cast<P*>(v);
    };
    auto pin = [&]<typename P>(P*& q, size_t bytes) {
        void* v = nullptr;
        if (!err.empty()) return;
        if (cudaHostAlloc(&v, bytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "nemotronh: out of pinned memory for the drafter";
            return;
        }
        pinned_.push_back(v);
        q = static_cast<P*>(v);
    };
    dk_.assign(L, nullptr), dv_.assign(L, nullptr);
    for (size_t l = 0; l < L; ++l) {
        dev(dk_[l], (size_t) cells_ * K * 2);
        dev(dv_[l], (size_t) cells_ * K * 2);
    }
    dev(taps_, T * (size_t) d.window * E * 2);
    dev(cat_, (size_t) kChunk * T * E * 2);
    dev(feat_, (size_t) kChunk * E * 4);
    dev(ck_, (size_t) kChunk * K * 4), dev(cv_, (size_t) kChunk * K * 4);
    dev(cpos_, (size_t) kChunk * 3 * 4);
    dev(x_, B * E * 4), dev(xn_, B * E * 4), dev(dyn_, B * 4 * E / d.conv_group * 4), dev(bh_, B * E * 4);
    dev(bq_, B * Q * 4), dev(bk_, B * K * 4), dev(bv_, B * K * 4), dev(bqo_, B * Q * 4), dev(bao_, B * Q * 4);
    dev(battn_, kernels::gqa_decode_scratch_floats(cells_, (int) B, d.n_head, d.head_dim) * 4);
    dev(tmp_, B * E * 4), dev(gate_, B * F * 4), dev(up_, B * F * 4);
    // the products' bf16 rows: a chunk of the context's, or a block's widest input
    dev(act_, std::max((size_t) kChunk * E, B * std::max({E, Q, F})) * 2);
    dev(hbuf_, B * F * 2);
    dev(bpos_, B * 3 * 4), dev(tok_, B * 4);
    dev(logits_, B * (size_t) vocab_ * 4), dev(sel_, B * (size_t) d.rank * 4);
    dev(lp_, B * (size_t) kernels::kLogprobStride * 4);
    dev(lp_scratch_, kernels::row_logprobs_scratch_floats((int) B, vocab_) * 4);
    dev(confd_, B * 4), dev(idsd_, B * 4);
    pin(h_ids_, B * 4), pin(h_conf_, B * 4);
    // every product's scratch
    std::size_t floats = 1, tickets = 1;
    const auto need = [&](int width, std::initializer_list<Ops::Out> m) {
        for (const Ops::Out& o : m)
            if (o.w.fmt != m.begin()->w.fmt) err = "nemotronh: a drafter product mixes matrix types";
        if (!err.empty()) return;
        std::size_t f = 0, t = 0;
        wg::workspace_need(Ops::call(width, m), f, t);
        floats = std::max(floats, f), tickets = std::max(tickets, t);
    };
    const int64_t dyn = 4 * (int64_t) E_ / d.conv_group;
    need((int) (T * E), {Ops::out(weight("fc"), E_, nullptr)});
    need(E_, {Ops::out(weight("selector.hidden"), d.rank, nullptr)});
    for (int l = 0; l < d.n_layers; ++l) {
        need(E_, {Ops::out(mat(l, "attn_k"), (int64_t) K, nullptr), Ops::out(mat(l, "attn_v"), (int64_t) K, nullptr)});
        need(E_, {Ops::out(mat(l, "attn_q"), (int64_t) Q, nullptr), Ops::out(mat(l, "attn_k"), (int64_t) K, nullptr),
                  Ops::out(mat(l, "attn_v"), (int64_t) K, nullptr)});
        need(E_, {Ops::out(mat(l, "attn_conv"), dyn, nullptr)});
        need(E_, {Ops::out(mat(l, "ffn_conv"), dyn, nullptr)});
        need(E_, {Ops::out(mat(l, "ffn_gate"), (int64_t) F, nullptr), Ops::out(mat(l, "ffn_up"), (int64_t) F, nullptr)});
        need((int) Q, {Ops::out(mat(l, "attn_output"), E_, nullptr)});
        need((int) F, {Ops::out(mat(l, "ffn_down"), E_, nullptr)});
    }
    dev(ws_.partial, floats * 4), dev(ws_.tickets, tickets * 4);
    ws_.partial_floats = floats, ws_.tickets_n = tickets;
    if (!err.empty()) return false;
    if (cudaMemset(ws_.tickets, 0, tickets * 4) != cudaSuccess) {
        err = "nemotronh: clearing the drafter's scratch failed";
        return false;
    }
    return true;
}

int Drafter::tap_of(int l) const {
    const auto it = std::find(d_->taps.begin(), d_->taps.end(), l);
    return it == d_->taps.end() ? -1 : (int) (it - d_->taps.begin());
}

void Drafter::tap(int j, const float* x, int row, int n, cudaStream_t s) {
    const size_t at = ((size_t) j * d_->window + (size_t) row) * E_;
    for (int r = 0; r < n; r += kChunk)
        wg::pack(x + (size_t) r * E_, E_, E_, std::min(kChunk, n - r), taps_ + at + (size_t) r * E_, s);
}

void Drafter::commit(int64_t pos, int n, cudaStream_t s) {
    const int T = (int) d_->taps.size();
    const size_t E = (size_t) E_;
    Ops ops{*this, s};
    const spec::dflash2::Shape sh = shape_of(*d_, E_);
    const float* norm = static_cast<const float*>(model_->tensor("dflash2.hidden_norm.weight")->ptr);
    const Weight fc = weight("fc");
    for (int r = 0; r < n; r += kChunk) {
        const int m = std::min(kChunk, n - r);
        for (int j = 0; j < T; ++j)
            cudaMemcpy2DAsync(cat_ + (size_t) j * E, T * E * 2, taps_ + ((size_t) j * d_->window + (size_t) r) * E, E * 2, E * 2,
                              (size_t) m, cudaMemcpyDeviceToDevice, s);
        ops.run(T * E_, cat_, m, {Ops::out(fc, E_, feat_)});
        wg::norm_pack(feat_, norm, d_->eps, E_, m, act_, nullptr, s);
        positions(cpos_, m, pos + r, s);
        spec::dflash2::context_layers(ops, d_->n_layers, sh, act_, ck_, cv_, cpos_, m, dk_.data(), dv_.data(), pos + r, cells_, s);
    }
    ring_.commit(pos, n);
}

const float* Drafter::rows(int64_t pos, cudaStream_t s) {
    const int B = d_->block;
    positions(bpos_, B, pos, s);
    Ops ops{*this, s};
    spec::dflash2::Scratch<float> sc;
    sc.x = x_, sc.xn = xn_, sc.dyn = dyn_, sc.bh = bh_, sc.bq = bq_, sc.bk = bk_, sc.bv = bv_, sc.bqo = bqo_;
    sc.battn = battn_, sc.bao = bao_, sc.tmp = tmp_, sc.h = gate_, sc.bpos = bpos_;
    const spec::dflash2::Seg seg{dk_.data(), dv_.data(), pos, B, cells_, ring_.from, nullptr};
    const int r0[2] = {0, B};
    spec::dflash2::block_layers(ops, d_->n_layers, shape_of(*d_, E_), sc, &seg, 1, r0, B, cells_, s);
    ring_.written(pos + B);   // the block's own keys are in the ring
    kernels::rms_norm_rows(x_ + E_, static_cast<const float*>(model_->tensor("dflash2.norm.weight")->ptr), bh_, B - 1, E_, d_->eps, s);
    return bh_;
}

void Drafter::pick(int32_t anchor, cudaStream_t s) {
    const int n = d_->block - 1;
    int32_t tokens[kDraftMax];
    std::fill(tokens, tokens + d_->block, d_->mask_id);
    tokens[0] = anchor;
    cudaMemcpyAsync(tok_, tokens, (size_t) d_->block * 4, cudaMemcpyHostToDevice, s);
    Ops ops{*this, s};
    wg::pack(bh_, E_, E_, n, act_, s);
    ops.run(E_, act_, n, {Ops::out(weight("selector.hidden"), d_->rank, sel_)});
    spec::dflash2::draft_path(logits_, vocab_, d_->block, tok_ + 1, d_->top_k, lp_, lp_scratch_, sel_,
                              static_cast<const uint16_t*>(model_->tensor("dflash2.selector.pred")->ptr),
                              static_cast<const uint16_t*>(model_->tensor("dflash2.selector.succ")->ptr), d_->rank, tok_, idsd_, confd_,
                              kernels::CandidateDraw{}, s);
    cudaMemcpyAsync(h_ids_, idsd_, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_, confd_, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
}

}  // namespace basalt::models::nemotronh
