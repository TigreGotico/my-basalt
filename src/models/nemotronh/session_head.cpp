// src/models/nemotronh/session_head.cpp - one nemotronh conversation's logits and what is drawn from them: the copied rows, the
// bias, resampling, log-probabilities, and the MTP block that drafts from the hidden rows the forward pass kept.
#include "models/nemotronh/session.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "models/nemotronh/kernels/ops.hpp"
#include "models/nemotronh/model.hpp"
#include "models/nemotronh/session_scratch.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

// A window's routed experts, every one on the card: one call over as many rows as its buffers hold, so an expert that several
// rows route to reads its weights once.  The sum then takes the rows a block at a time.
void NemotronSession::resident_moe(int layer, const kernels::NativeExpertLayout& L, const float* lat, int T, float* esum) {
    const int W = g_.expert_io(), K = g_.n_used, at_once = kMaxSumRows / K;
    Scratch* s = cur_;
    for (int t0 = 0; t0 < T; t0 += at_once) {
        const int nt = std::min(at_once, T - t0);
        kernels::native_quantize_q8_1(lat + (size_t) t0 * W, x_q8_, W, nt, stream_);
        resident_.run(layer, L, s->rids + (size_t) t0 * K, nt, K, x_q8_, ex_scr_, ex_rows_, stream_);
        for (int b = 0; b < nt; b += kBlockTokens) {
            const int nb = std::min(kBlockTokens, nt - b), row = t0 + b;
            RowPtrs rp{};
            for (int r = 0; r < nb * K; ++r) rp.p[r] = ex_rows_ + (size_t) (b * K + r) * W;
            weighted_sum_block(rp, s->rweights + (size_t) row * K, nb, K, W, esum + (size_t) row * W, stream_);
        }
    }
}

uint64_t state_bytes(const Geometry& g, uint64_t context) {
    const uint64_t nm = (uint64_t) g.count('M'), na = (uint64_t) g.count('*');
    const uint64_t ssm = nm * (uint64_t) g.ssm_heads * g.ssm_head_dim() * g.ssm_state * sizeof(float);
    const uint64_t conv = nm * (uint64_t) std::max(g.ssm_conv - 1, 0) * g.conv_dim() * sizeof(float);
    const uint64_t kv = na * 2ull * context * (uint64_t) g.n_head_kv * g.head_dim * sizeof(uint16_t);
    return ssm + conv + kv;
}

// Whether this window's MoE layers run with every expert on the card, and the log's word of it.
void NemotronSession::begin_moe() {
    core::ExpertTier* tier = model_.tier();
    std::string why;
    if (tier && !resident_.collect(*tier, stream_, why)) basalt::log::warn("basalt nemotronh", "%s", why.c_str());
    const bool on = tier && resident_.begin(*tier, stream_);
    if (on != resident_on_)
        basalt::log::info("basalt nemotronh", on ? "every expert is on the card: the card plans the experts' work"
                                                 : "the host plans the experts' work");
    resident_on_ = on;
}

model::Result NemotronSession::copy_logits(int row, float* out) {
    if (!ran_) return {model::Status::Error, "nemotronh: no window has run, so there are no logits to read"};
    if (row < 0 || row >= logit_rows_)
        return {model::Status::Error, "nemotronh: row " + std::to_string(row) + " is outside the last window's " + std::to_string(logit_rows_) + " rows"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, rows_ + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the logits copy failed"};
    return {};
}

model::Result NemotronSession::set_logit_bias(const float* bias) {
    std::string err;
    if (!head_.set_bias(bias, stream_, err)) return {model::Status::Error, "nemotronh: " + err};
    return {};
}

model::Result NemotronSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ran_) return {model::Status::Error, "nemotronh: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= logit_rows_) return {model::Status::Error, "nemotronh: row " + std::to_string(row) + " is outside the last window"};
    std::string err;
    const core::HeadRows rows{rows_, stream_, head_.history(), head_.history_len()};
    if (!head_.redraw(rows, row, sampling_, allow_mask, bias, true, pick_, &token, err)) return {model::Status::Error, "nemotronh: " + err};
    return {};
}

model::Result NemotronSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!ran_ || row0 < 0 || n < 1 || row0 + n > logit_rows_)
        return {model::Status::Error, "nemotronh: the session keeps the last window's logits only"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kMaxWindow, n_vocab_);
    if (!lp_ && (cudaMalloc(reinterpret_cast<void**>(&lp_), (scratch + (size_t) kMaxWindow * kernels::kLogprobStride) * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(reinterpret_cast<void**>(&lp_pick_), kMaxWindow * sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "nemotronh: out of device memory for the log probabilities"};
    float* d_out = lp_ + scratch;
    if (cudaMemcpyAsync(lp_pick_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the log probabilities failed"};
    kernels::row_logprobs(rows_ + (size_t) row0 * n_vocab_, n, n_vocab_, lp_pick_, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the log probabilities failed"};
    return {};
}

void NemotronSession::keep_hidden(const float* X, int T0, int T, int64_t pos) {
    const Geometry& g = g_;
    const DevTensor* on = model_.tensor("output_norm.weight");
    const int E = g.n_embd;
    for (int i = std::max(T0, T - kRing); i < T; ++i)
        kernels::rms_norm_rows(X + (size_t) i * E, (const float*) on->ptr, hring_ + (size_t) ((pos + i) % kRing) * E, 1, E,
                               g.rms_eps, stream_);
}

bool NemotronSession::mtp_open(std::string& err) {
    const Geometry& g = g_;
    const size_t rows = (size_t) (ws_ ? chunk_ : std::max(kRing, kMaxWindow));   // a prompt chunk, or a window and what the block still has to read
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&hring_), (size_t) kRing * g.n_embd * sizeof(float)), "the MTP ring", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mh_), rows * g.n_embd * sizeof(float)), "the MTP rows", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mx_), rows * g.n_embd * sizeof(float)), "the MTP rows", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&me_), rows * g.n_embd * sizeof(float)), "the MTP rows", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mcat_), rows * 2 * g.n_embd * sizeof(float)), "the MTP rows", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mlogits_), (size_t) n_vocab_ * sizeof(float)), "the draft's logits", err))
        return false;
    h_mlogits_.resize((size_t) n_vocab_);
    return true;
}

void NemotronSession::mtp_clear_to(int64_t cell) {
    if (cell <= mtp_next_) return;
    const size_t width = (size_t) g_.n_head_kv * g_.head_dim, at = ((size_t) mtp_attn_ * context_ + (size_t) mtp_next_) * width;
    for (uint16_t* kv : {kv_k_, kv_v_}) cudaMemsetAsync(kv + at, 0, (size_t) (cell - mtp_next_) * width * sizeof(uint16_t), stream_);
}

bool NemotronSession::mtp_rows(const float* hid, const int32_t* next, int Tm, int64_t cell0, bool logits, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, L0 = g.n_layers, L1 = g.n_layers + 1;
    const DevTensor *eh = need(L0, "nextn.eh_proj.weight", err), *en = need(L0, "nextn.enorm.weight", err),
                    *hn = need(L0, "nextn.hnorm.weight", err), *n0 = need(L0, "attn_norm.weight", err), *n1 = need(L1, "attn_norm.weight", err),
                    *sh = need(L1, "nextn.shared_head_norm.weight", err), *head = need(-1, "output.weight", err);
    if (!err.empty()) return false;
    Scratch* s = cur_;
    mtp_clear_to(cell0);
    // eh_proj over [enorm(embedding of the next token) | hnorm(the hidden state)]
    if (!embed(next, Tm, mx_, err)) return false;
    kernels::rms_norm_rows(mx_, (const float*) en->ptr, me_, Tm, E, g.rms_eps, stream_);
    cudaMemcpy2DAsync(mcat_, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), Tm, cudaMemcpyDeviceToDevice, stream_);
    kernels::rms_norm_rows(hid, (const float*) hn->ptr, me_, Tm, E, g.rms_eps, stream_);
    cudaMemcpy2DAsync(mcat_ + E, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), Tm, cudaMemcpyDeviceToDevice, stream_);
    if (!proj(eh, mcat_, mx_, Tm, E, 2 * E, err)) return false;
    // the attention block over the MTP cache, then the MoE block
    kernels::rms_norm_rows(mx_, (const float*) n0->ptr, s->normed, Tm, E, g.rms_eps, stream_);
    if (!attention(L0, mtp_attn_, s->normed, s->mix, Tm, cell0, err)) return false;
    kernels::add_scaled(mx_, s->mix, nullptr, (int64_t) Tm * E, stream_);
    kernels::rms_norm_rows(mx_, (const float*) n1->ptr, s->normed, Tm, E, g.rms_eps, stream_);
    begin_moe();
    if (!moe(L1, s->normed, s->mix, Tm, err)) {
        finish_pending();
        return false;
    }
    if (resident_on_ && !resident_.queue_counts(stream_, err)) return false;
    kernels::add_scaled(mx_, s->mix, nullptr, (int64_t) Tm * E, stream_);
    bool ok = true;
    if (logits) {
        kernels::rms_norm_rows(mx_ + (size_t) (Tm - 1) * E, (const float*) sh->ptr, s->normed, 1, E, g.rms_eps, stream_);
        const bool wide = wide_;
        wide_ = false;
        ok = proj(head, s->normed, mlogits_, 1, g.n_vocab, E, err);
        wide_ = wide;
    }
    finish_pending();
    return ok && ck(cudaGetLastError(), "the MTP block", err);
}

bool NemotronSession::mtp_prompt(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    // cell t reads the hidden state at t and the token at t + 1: this read covers cells pos - 1 .. pos + T - 2
    const Geometry& g = g_;
    const int E = g.n_embd;
    const DevTensor* on = model_.tensor("output_norm.weight");
    const int first = pos > 0 ? 0 : 1;   // no cell before position 0
    const int Tm = T - first;
    if (pos > 0)
        cudaMemcpyAsync(mh_, hring_ + (size_t) ((pos - 1) % kRing) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    if (T > 1) kernels::rms_norm_rows(cur_->x, (const float*) on->ptr, mh_ + (size_t) (pos > 0 ? 1 : 0) * E, T - 1, E, g.rms_eps, stream_);
    keep_hidden(cur_->x, 0, T, pos);
    if (Tm > 0 && !mtp_rows(mh_, tokens + first, Tm, pos - 1 + first, false, err)) return false;
    mtp_next_ = pos + T - 1;
    return true;
}

bool NemotronSession::open_rewind(std::string& err) {
    const Geometry& g = g_;
    const size_t nm = (size_t) g.count('M');
    if (!nm) return true;
    const size_t state = nm * g.ssm_heads * g.ssm_head_dim() * g.ssm_state, row = nm * g.conv_dim();
    const size_t hist = row * std::max(g.ssm_conv - 1, 1);
    return ck(cudaMalloc(reinterpret_cast<void**>(&ssm_next_), state * sizeof(float)), "the drafted window's states", err) &&
           ck(cudaMalloc(reinterpret_cast<void**>(&hist_old_), hist * sizeof(float)), "the drafted window's histories", err) &&
           ck(cudaMalloc(reinterpret_cast<void**>(&kept_in_), row * kMaxWindow * sizeof(float)), "the drafted window's rows", err) &&
           ck(cudaMalloc(reinterpret_cast<void**>(&kept_xbc_), row * kMaxWindow * sizeof(float)), "the drafted window's rows", err) &&
           ck(cudaMalloc(reinterpret_cast<void**>(&kept_dt_), nm * kMaxWindow * g.ssm_heads * sizeof(float)),
              "the drafted window's time steps", err);
}

void NemotronSession::rewind(int keep) {
    if (!rewindable_ || keep < 0 || keep >= last_T_) return;
    rewindable_ = false;
    const Geometry& g = g_;
    const int C = g.conv_dim(), K = g.ssm_conv, H = g.ssm_heads, P = g.ssm_head_dim(), G = g.ssm_groups, N = g.ssm_state;
    const size_t state = (size_t) H * P * N, hist = (size_t) std::max(K - 1, 0) * C;
    std::string err;
    for (int l = 0; l < g.n_layers; ++l) {
        const int mi = mamba_index_[(size_t) l];
        if (mi < 0) continue;
        float* now = ssm_state_ + (size_t) mi * state;
        float* before = ssm_next_ + (size_t) mi * state;
        const size_t at = (size_t) mi * kMaxWindow;
        float* h = conv_hist_ + (size_t) mi * hist;
        cudaMemcpyAsync(h, hist_old_ + (size_t) mi * hist, hist * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        if (!keep) {
            cudaMemcpyAsync(now, before, state * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            continue;
        }
        conv_hist_update(h, kept_in_ + at * C, C, keep, C, K, stream_);
        // the window's own scan over the kept rows, from the states before it: the bits a window of `keep` rows leaves
        const DevTensor *a = need(l, "ssm_a", err), *d = need(l, "ssm_d", err), *dtb = need(l, "ssm_dt.bias", err);
        ssd_scan(kept_xbc_ + at * C, kept_dt_ + at * H, H, (const float*) a->ptr, (const float*) d->ptr, (const float*) dtb->ptr,
                 before, s_->y, keep, H, P, G, N, stream_, now);
    }
}

void NemotronSession::rewind_to(int64_t pos) {
    if (rewindable_ && pos >= last_pos0_ && pos < last_pos0_ + last_T_) rewind((int) (pos - last_pos0_));
    rewindable_ = false;
}

model::Result NemotronSession::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    for (int i = 0; i < n; ++i) {
        auto* s = dynamic_cast<NemotronSession*>(sessions[i]);
        if (!s || &s->model_ != &model_) return {model::Status::Error, "nemotronh: the rows of a session of another model"};
        s->rewind(kept[i]);
    }
    return {};
}

model::Result NemotronSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_ready_ = false;
    drafts_pending_ = 0;
    if (drafter_) {
        const int B = drafter_->block();
        if (n < 1 || !drafter_->ready(pos) || (uint64_t) pos + (uint64_t) B > context_) return {};
        std::string err;
        const DevTensor* head = need(-1, "output.weight", err);
        int32_t tokens[kMaxWindow];
        std::fill(tokens, tokens + B, model_.geo().draft.mask_id);
        tokens[0] = anchor;
        cur_ = s_.get();
        wide_ = false;
        if (!head || !embed(tokens, B, drafter_->input(), err) ||
            !proj(head, drafter_->rows(pos, stream_), drafter_->logits(), B - 1, g_.n_vocab, g_.n_embd, err))
            return {model::Status::Error, err};
        drafter_->pick(anchor, stream_);
        if (!ck(cudaGetLastError(), "the drafter", err)) return {model::Status::Error, err};
        drafts_pending_ = B - 1;
        return {};
    }
    if (!mtp_ || n < 1 || pos < 1) return {};
    const Geometry& g = g_;
    const int E = g.n_embd;
    // the cells since the last one written: their hidden rows are in the ring, their next tokens the last window's
    int64_t first = std::max<int64_t>(mtp_next_, pos - kRing + 1);
    for (int64_t t = first; t < pos - 1; ++t)
        if (t + 1 < last_pos0_ || t + 1 >= last_pos0_ + last_T_) first = t + 1;   // a token this session never saw: skip ahead
    const int Tm = (int) (pos - first);
    std::vector<int32_t> next((size_t) Tm);
    for (int i = 0; i < Tm; ++i) {
        const int64_t t = first + i;
        next[(size_t) i] = t + 1 == pos ? anchor : last_tokens_[(size_t) (t + 1 - last_pos0_)];
        cudaMemcpyAsync(mh_ + (size_t) i * E, hring_ + (size_t) (t % kRing) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    }
    std::string err;
    cur_ = s_.get();
    wide_ = false;
    if (!mtp_rows(mh_, next.data(), Tm, first, true, err)) return {model::Status::Error, err};
    mtp_next_ = pos;
    if (cudaMemcpyAsync(h_mlogits_.data(), mlogits_, h_mlogits_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the draft's logits copy failed"};
    int best = 0;
    for (int v = 1; v < n_vocab_; ++v)
        if (h_mlogits_[(size_t) v] > h_mlogits_[(size_t) best]) best = v;
    double sum = 0.0;
    for (float v : h_mlogits_) sum += std::exp((double) v - h_mlogits_[(size_t) best]);
    draft_id_ = best;
    draft_conf_ = (float) (1.0 / sum);
    draft_ready_ = true;
    return {};
}

model::Result NemotronSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (drafts_pending_) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "nemotronh: the drafter failed"};
        n = std::min(drafts_pending_, max_n);
        for (int i = 0; i < n; ++i) {
            ids[i] = drafter_->ids()[i];
            if (conf) conf[i] = drafter_->conf()[i];
        }
        drafts_pending_ = 0;
        return {};
    }
    if (!draft_ready_) return {};
    n = std::min(max_n, 1);   // one MTP block, one draft
    if (n > 0) {
        ids[0] = draft_id_;
        if (conf) conf[0] = draft_conf_;
    }
    draft_ready_ = false;
    return {};
}

void NemotronSession::end_prompt() {
    if (core::ExpertTier* t = model_.tier()) t->grow();
}

void NemotronSession::finish_pending() {
    if (!pend_ || !pend_->on) return;
    core::ExpertTier* tier = model_.tier();
    tier->finish_cpu();
    pend_->jw.raise();
    tier->promote(pend_->layer, pend_->lk);
    pend_->on = false;
}

void NemotronSession::reset_states() {
    rewindable_ = false;   // a window to take back belongs to the conversation that ends here
    if (drafter_) drafter_->reset();
    const Geometry& g = g_;
    const int nm = g.count('M');
    if (ssm_state_) cudaMemsetAsync(ssm_state_, 0, (size_t) nm * g.ssm_heads * g.ssm_head_dim() * g.ssm_state * sizeof(float), stream_);
    if (conv_hist_) cudaMemsetAsync(conv_hist_, 0, (size_t) nm * std::max(g.ssm_conv - 1, 0) * g.conv_dim() * sizeof(float), stream_);
}

}  // namespace basalt::models::nemotronh
