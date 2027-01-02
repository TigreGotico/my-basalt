// tests/models/nemotronh/ops_parity.cpp - the nemotronh kernels against double CPU references at Nemotron 3 Super's geometry:
// the Mamba-2 conv and its history, the selective scan (a window, and the same window one token at a time, which must give
// the same state), the gated group norm, the 128-wide attention over an fp16 cache, relu^2 and the expert sum.
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/attn128.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "models/nemotronh/kernels/ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::models::nemotronh;

namespace {

int failures = 0;
std::mt19937 rng(7);

std::vector<float> rnd(size_t n, float scale = 1.f) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

float* dev(const std::vector<float>& h) {
    float* d = nullptr;
    cudaMalloc((void**) &d, std::max<size_t>(h.size(), 1) * 4);
    cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    return d;
}

std::vector<float> host(const float* d, size_t n) {
    std::vector<float> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    return h;
}

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-300));
    const bool ok = rel < tol && std::isfinite(rel);
    std::printf("%-44s rel %.2e  max abs %.2e  %s\n", what, rel, mx, ok ? "ok" : "FAIL");
    failures += !ok;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }
double softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

void check_conv() {
    const int T = 5, C = 10240, K = 4, ld = C + 16;
    auto in = rnd((size_t) T * ld), w = rnd((size_t) C * K, 0.3f), b = rnd(C, 0.1f), hist = rnd((size_t) (K - 1) * C);
    float *din = dev(in), *dw = dev(w), *db = dev(b), *dh = dev(hist), *dout = dev(std::vector<float>((size_t) T * C));
    mamba_conv(din, ld, dw, db, dh, dout, T, C, K, nullptr);
    std::vector<double> ref((size_t) T * C);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            double acc = b[c];
            for (int k = 0; k < K; ++k) {
                const int j = t - (K - 1) + k;
                acc += (double) w[(size_t) c * K + k] * (j >= 0 ? in[(size_t) j * ld + c] : hist[(size_t) ((K - 1) + j) * C + c]);
            }
            ref[(size_t) t * C + c] = silu(acc);
        }
    report("mamba_conv 5 x 10240, kernel 4", host(dout, ref.size()), ref, 1e-5);
    conv_hist_update(dh, din, ld, T, C, K, nullptr);
    std::vector<double> want((size_t) (K - 1) * C);
    for (int i = 0; i < K - 1; ++i)
        for (int c = 0; c < C; ++c) want[(size_t) i * C + c] = in[(size_t) (T - (K - 1) + i) * ld + c];
    report("conv_hist_update (window of 5)", host(dh, want.size()), want, 1e-12);
    // a window shorter than the history: the old rows shift
    cudaMemcpy(dh, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice);
    conv_hist_update(dh, din, ld, 1, C, K, nullptr);
    for (int i = 0; i < K - 1; ++i)
        for (int c = 0; c < C; ++c) want[(size_t) i * C + c] = i + 1 < K - 1 ? hist[(size_t) (i + 1) * C + c] : in[c];
    report("conv_hist_update (window of 1)", host(dh, want.size()), want, 1e-12);
    for (float* p : {din, dw, db, dh, dout}) cudaFree(p);
}

void scan_ref(const std::vector<float>& xbc, const std::vector<float>& dt, int ld_dt, const std::vector<float>& A,
              const std::vector<float>& D, const std::vector<float>& db, std::vector<double>& S, std::vector<double>& y, int T, int H,
              int P, int G, int N) {
    const int HP = H * P, CD = HP + 2 * G * N;
    y.assign((size_t) T * HP, 0.0);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / G);
            const double d = softplus(dt[(size_t) t * ld_dt + h] + db[h]), dA = std::exp(d * A[h]);
            for (int p = 0; p < P; ++p) {
                const double x = xbc[(size_t) t * CD + h * P + p];
                double acc = 0;
                for (int n = 0; n < N; ++n) {
                    double& s = S[((size_t) h * P + p) * N + n];
                    s = s * dA + d * x * xbc[(size_t) t * CD + HP + g * N + n];
                    acc += s * xbc[(size_t) t * CD + HP + G * N + g * N + n];
                }
                y[(size_t) t * HP + h * P + p] = acc + D[h] * x;
            }
        }
}

// T above 16 crosses the stages of rows the kernel holds at once.
void check_scan(int T, int H, int P, int N) {
    const int G = 8, HP = H * P, CD = HP + 2 * G * N, ld_dt = H + 3;
    auto xbc = rnd((size_t) T * CD, 0.5f), dt = rnd((size_t) T * ld_dt, 0.5f), D = rnd(H, 0.5f), db = rnd(H, 0.3f);
    std::vector<float> A(H);
    for (int h = 0; h < H; ++h) A[h] = -std::exp(0.05f * (float) (h % 16));
    auto s0 = rnd((size_t) H * P * N, 0.2f);
    float *dx = dev(xbc), *ddt = dev(dt), *dA = dev(A), *dD = dev(D), *ddb = dev(db), *dS = dev(s0), *dy = dev(std::vector<float>((size_t) T * HP));
    ssd_scan(dx, ddt, ld_dt, dA, dD, ddb, dS, dy, T, H, P, G, N, nullptr);
    std::vector<double> S(s0.begin(), s0.end()), y;
    scan_ref(xbc, dt, ld_dt, A, D, db, S, y, T, H, P, G, N);
    char what[96];
    std::snprintf(what, sizeof what, "ssd_scan %d tokens, %d heads x %d x %d", T, H, P, N);
    report(what, host(dy, y.size()), y, 1e-4);
    report("ssd_scan state after the window", host(dS, S.size()), S, 1e-4);
    // the same window token by token from the same start: the same state
    float* dS1 = dev(s0);
    for (int t = 0; t < T; ++t) ssd_scan(dx + (size_t) t * CD, ddt + (size_t) t * ld_dt, ld_dt, dA, dD, ddb, dS1, dy, 1, H, P, G, N, nullptr);
    const auto a = host(dS, S.size()), b = host(dS1, S.size());
    std::vector<double> bd(b.begin(), b.end());
    report("ssd_scan one token at a time = the window", a, bd, 1e-6);
    // a scan aside (a drafted window): the state stays as it was, and scanning the kept rows from it again gives theirs
    float* dS2 = dev(s0);
    float* dNext = dev(std::vector<float>(s0.size()));
    float* dS3 = dev(s0);
    ssd_scan(dx, ddt, ld_dt, dA, dD, ddb, dS2, dy, 2, H, P, G, N, nullptr, dNext);
    const auto kept = host(dS2, S.size());
    report("ssd_scan aside leaves the state", kept, std::vector<double>(s0.begin(), s0.end()), 1e-12);
    ssd_scan(dx, ddt, ld_dt, dA, dD, ddb, dS2, dy, 1, H, P, G, N, nullptr, dNext);
    ssd_scan(dx, ddt, ld_dt, dA, dD, ddb, dS3, dy, 1, H, P, G, N, nullptr);
    const auto again = host(dNext, S.size()), one = host(dS3, S.size());
    report("ssd_scan of the kept row from the old state = that row alone", again, std::vector<double>(one.begin(), one.end()), 1e-12);
    for (float* p : {dx, ddt, dA, dD, ddb, dS, dS1, dy, dS2, dNext, dS3}) cudaFree(p);
}

void check_norm() {
    const int T = 3, n = 8192, groups = 8, ld_z = n + 64;
    auto y = rnd((size_t) T * n), z = rnd((size_t) T * ld_z), w = rnd(n, 0.5f);
    float *dy = dev(y), *dz = dev(z), *dw = dev(w), *dout = dev(std::vector<float>((size_t) T * n));
    gated_group_norm(dy, dz, ld_z, dw, dout, T, n, groups, 1e-5f, nullptr);
    std::vector<double> ref((size_t) T * n);
    const int gs = n / groups;
    for (int t = 0; t < T; ++t)
        for (int g = 0; g < groups; ++g) {
            double ss = 0;
            for (int i = 0; i < gs; ++i) {
                const double v = y[(size_t) t * n + g * gs + i] * silu(z[(size_t) t * ld_z + g * gs + i]);
                ss += v * v;
            }
            const double sc = 1.0 / std::sqrt(ss / gs + 1e-5);
            for (int i = 0; i < gs; ++i) {
                const int k = g * gs + i;
                ref[(size_t) t * n + k] = w[k] * y[(size_t) t * n + k] * silu(z[(size_t) t * ld_z + k]) * sc;
            }
        }
    report("gated_group_norm 3 x 8192, 8 groups", host(dout, ref.size()), ref, 1e-5);
    for (float* p : {dy, dz, dw, dout}) cudaFree(p);
}

// The shared kernel's decode chunks and merge, its prompt block, or ops.cu's for the head counts it does not take.
enum class Attn { Decode, Prompt, Other };

void check_attn(Attn kind, int T, int64_t pos0, int NH = 32, int NKV = 2) {
    const int HD = 128;
    const int64_t cells = pos0 + T;
    auto q = rnd((size_t) T * NH * HD), k = rnd((size_t) cells * NKV * HD), v = rnd((size_t) cells * NKV * HD);
    uint16_t *kc, *vc;
    cudaMalloc((void**) &kc, (size_t) cells * NKV * HD * 2);
    cudaMalloc((void**) &vc, (size_t) cells * NKV * HD * 2);
    float *dk = dev(k), *dv = dev(v), *dq = dev(q), *dout = dev(std::vector<float>((size_t) T * NH * HD));
    kv_write(dk, dv, kc, vc, 0, (int) cells, NKV, HD, nullptr);   // every cell, the window's own included
    if (kind == Attn::Other) {
        attn128(dq, kc, vc, dout, pos0, T, NH, NKV, nullptr);
    } else if (kind == Attn::Prompt) {
        basalt::kernels::attn128_prompt({dq, pos0, nullptr, {NH, NKV}, {kc, vc, cells, NKV * HD * 2}, dout}, T, nullptr);
    } else {
        std::vector<int32_t> at((size_t) T);
        std::iota(at.begin(), at.end(), (int32_t) pos0);
        int32_t* dat;
        cudaMalloc((void**) &dat, (size_t) T * 4);
        cudaMemcpy(dat, at.data(), (size_t) T * 4, cudaMemcpyHostToDevice);
        float* scr;
        cudaMalloc((void**) &scr, basalt::kernels::attn128_scratch_floats(T, NH) * 4);
        basalt::kernels::Attn128Segs kv;
        kv.c[0] = {kc, vc, cells, NKV * HD * 2};
        basalt::kernels::attn128_chunks(dq, dat, {NH, NKV}, kv, cells, scr, T, nullptr);
        basalt::kernels::attn128_merge({dat, nullptr, {NH, NKV}, scr, dout, nullptr}, T, nullptr);
        cudaFree(dat);
        cudaFree(scr);
    }
    std::vector<double> ref((size_t) T * NH * HD);
    auto h16 = [](float x) { return (double) __half2float(__float2half(x)); };
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) {
            const int kv = h / (NH / NKV);
            const int64_t n = pos0 + t + 1;
            std::vector<double> s((size_t) n);
            double m = -1e300;
            for (int64_t c = 0; c < n; ++c) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += q[((size_t) t * NH + h) * HD + i] * h16(k[((size_t) c * NKV + kv) * HD + i]);
                s[(size_t) c] = d / std::sqrt((double) HD);
                m = std::max(m, s[(size_t) c]);
            }
            double l = 0;
            for (auto& x : s) l += (x = std::exp(x - m));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t c = 0; c < n; ++c) o += s[(size_t) c] * h16(v[((size_t) c * NKV + kv) * HD + i]);
                ref[((size_t) t * NH + h) * HD + i] = o / l;
            }
        }
    char what[96];
    const char* name = kind == Attn::Decode ? "decode" : kind == Attn::Prompt ? "prompt" : "fallback";
    std::snprintf(what, sizeof what, "attn128 %s %d heads / %d KV, %d rows from %d", name, NH, NKV, T, (int) pos0);
    // the shared kernel rounds queries and probabilities to fp16; ops.cu's computes in fp32
    report(what, host(dout, ref.size()), ref, kind == Attn::Other ? 1e-4 : 5e-4);
    for (float* p : {dk, dv, dq, dout}) cudaFree(p);
    cudaFree(kc);
    cudaFree(vc);
}

// A decode row's bits do not depend on the other rows of its window.
void check_attn_window(int64_t pos0) {
    const int NH = 32, NKV = 2, HD = 128, T = 8;
    const int64_t cells = pos0 + T;
    auto q = rnd((size_t) T * NH * HD), k = rnd((size_t) cells * NKV * HD);
    uint16_t* kc;
    cudaMalloc((void**) &kc, (size_t) cells * NKV * HD * 2);
    float *dk = dev(k), *dq = dev(q), *dout = dev(std::vector<float>((size_t) T * NH * HD)), *scr;
    kv_write(dk, dk, kc, kc, 0, (int) cells, NKV, HD, nullptr);
    std::vector<int32_t> at((size_t) T);
    std::iota(at.begin(), at.end(), (int32_t) pos0);
    int32_t* dat;
    cudaMalloc((void**) &dat, (size_t) T * 4);
    cudaMemcpy(dat, at.data(), (size_t) T * 4, cudaMemcpyHostToDevice);
    cudaMalloc((void**) &scr, basalt::kernels::attn128_scratch_floats(T, NH) * 4);
    basalt::kernels::Attn128Segs kv;
    kv.c[0] = {kc, kc, cells, NKV * HD * 2};
    auto run = [&](int row, int n) {
        basalt::kernels::attn128_chunks(dq + (size_t) row * NH * HD, dat + row, {NH, NKV}, kv, pos0 + row + n, scr, n, nullptr);
        basalt::kernels::attn128_merge({dat + row, nullptr, {NH, NKV}, scr, dout + (size_t) row * NH * HD, nullptr}, n, nullptr);
    };
    run(0, T);
    const auto whole = host(dout, (size_t) T * NH * HD);
    for (int t = 0; t < T; ++t) run(t, 1);
    const auto single = host(dout, whole.size());
    const bool same = !std::memcmp(single.data(), whole.data(), whole.size() * 4);
    std::printf("%-44s %s\n", "attn128 decode: 8 rows and one by one", same ? "ok" : "FAIL");
    failures += !same;
    for (float* p : {dk, dq, dout, scr}) cudaFree(p);
    cudaFree(dat);
    cudaFree(kc);
}

void check_relu2_and_sum() {
    auto x = rnd(5000);
    float* dx = dev(x);
    relu2(dx, (int64_t) x.size(), nullptr);
    std::vector<double> ref(x.size());
    for (size_t i = 0; i < x.size(); ++i) ref[i] = x[i] > 0 ? (double) x[i] * x[i] : 0.0;
    report("relu2", host(dx, x.size()), ref, 1e-7);
    cudaFree(dx);
    const int nt = 4, K = 22, n = 1024;
    std::vector<std::vector<float>> rows((size_t) nt * K);
    std::vector<float*> drows;
    RowPtrs rp{};
    for (int r = 0; r < nt * K; ++r) {
        rows[(size_t) r] = rnd(n);
        drows.push_back(dev(rows[(size_t) r]));
        rp.p[r] = drows.back();
    }
    auto w = rnd((size_t) nt * K, 0.3f);
    float *dw = dev(w), *dout = dev(std::vector<float>((size_t) nt * n));
    weighted_sum_block(rp, dw, nt, K, n, dout, nullptr);
    std::vector<double> sref((size_t) nt * n, 0.0);
    for (int t = 0; t < nt; ++t)
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < n; ++i) sref[(size_t) t * n + i] += (double) w[(size_t) t * K + k] * rows[(size_t) t * K + k][(size_t) i];
    report("weighted_sum_block 4 tokens x 22 experts", host(dout, sref.size()), sref, 1e-6);
    for (float* p : drows) cudaFree(p);
    cudaFree(dw);
    cudaFree(dout);
}


void check_router() {
    const int T = 3, NE = 512, E = 4096, K = 22;
    const float scale = 5.f;
    auto x = rnd((size_t) T * E), w = rnd((size_t) NE * E, 0.02f), bias = rnd(NE, 0.05f);
    float *dx = dev(x), *dw = dev(w), *db = dev(bias), *dl = dev(std::vector<float>((size_t) T * NE));
    float* dwt = dev(std::vector<float>((size_t) T * K));
    int32_t* did = nullptr;
    cudaMalloc((void**) &did, (size_t) T * K * 4);
    basalt::kernels::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = scale;
    ra.gate = basalt::kernels::RouterGate::Sigmoid;
    basalt::kernels::router(dx, dw, db, T, ra, dl, did, dwt, nullptr);
    std::vector<int32_t> ids((size_t) T * K);
    cudaDeviceSynchronize();
    cudaMemcpy(ids.data(), did, ids.size() * 4, cudaMemcpyDeviceToHost);
    const auto wts = host(dwt, (size_t) T * K);
    int wrong = 0;
    std::vector<double> ref_w((size_t) T * K);
    std::vector<float> got_w((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<double> sg(NE), ch(NE);
        for (int e = 0; e < NE; ++e) {
            double l = 0;
            for (int i = 0; i < E; ++i) l += (double) x[(size_t) t * E + i] * w[(size_t) e * E + i];
            sg[e] = 1.0 / (1.0 + std::exp(-l));
            ch[e] = sg[e] + bias[e];
        }
        std::vector<int> order(NE);
        for (int e = 0; e < NE; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) { return ch[a] > ch[b] || (ch[a] == ch[b] && a < b); });
        double sum = 0;
        for (int r = 0; r < K; ++r) sum += sg[order[r]];
        for (int r = 0; r < K; ++r) {
            const int e = order[r];
            int at = -1;
            for (int j = 0; j < K; ++j)
                if (ids[(size_t) t * K + j] == e) at = j;
            if (at < 0) {
                ++wrong;
                continue;
            }
            ref_w[(size_t) t * K + r] = sg[e] / sum * scale;
            got_w[(size_t) t * K + r] = wts[(size_t) t * K + at];
        }
    }
    std::printf("%-44s %d of %d picks differ\n", "router 512 experts top-22: the picks", wrong, T * K);
    failures += wrong != 0;
    report("router 512 experts top-22: the weights", got_w, ref_w, 1e-5);
    for (float* p : {dx, dw, db, dl, dwt}) cudaFree(p);
    cudaFree(did);
}


void check_prompt_kernels() {
    // relu2_rows over three experts' rows with their NVFP4 scales, and without scales
    const int F = 2688, n = 3;
    const int32_t bounds_h[n + 1] = {0, 5, 6, 13};
    const int rows = bounds_h[n];
    auto u = rnd((size_t) rows * F);
    std::vector<float> tails = {0.5f, 0.5f, 2.f, 0.f, 1.5f, 1.5f, 0.25f, 0.f, 0.75f, 0.75f, 3.f, 0.f};
    float *du = dev(u), *dt = dev(tails), *dh = dev(std::vector<float>((size_t) rows * F));
    int32_t* db = nullptr;
    cudaMalloc((void**) &db, sizeof bounds_h);
    cudaMemcpy(db, bounds_h, sizeof bounds_h, cudaMemcpyHostToDevice);
    relu2_rows(du, dh, rows, F, dt, db, n, nullptr);
    std::vector<double> ref((size_t) rows * F);
    for (int r = 0; r < rows; ++r) {
        int q = 0;
        while (q + 1 < n && r >= bounds_h[q + 1]) ++q;
        for (int i = 0; i < F; ++i) {
            const double v = std::max(0.0, (double) tails[4 * q] * u[(size_t) r * F + i]);
            ref[(size_t) r * F + i] = v * v * tails[4 * q + 2];
        }
    }
    report("relu2_rows 13 rows x 2688, 3 experts' scales", host(dh, ref.size()), ref, 1e-6);
    relu2_rows(du, dh, rows, F, nullptr, db, n, nullptr);
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = u[i] > 0 ? (double) u[i] * u[i] : 0.0;
    report("relu2_rows without scales", host(dh, ref.size()), ref, 1e-6);
    // scatter_rows_add: three experts' rows into 6 tokens' sums, an expert's tokens all different, in expert order
    const int T = 6, K = 3, W = 1024;
    const int n_rows = 11;
    const int32_t tok_h[n_rows] = {0, 2, 3, 5, 1, 2, 4, 0, 1, 3, 5};      // experts of 4, 3 and 4 rows
    const int32_t pair_h[n_rows] = {0, 7, 9, 15, 3, 6, 12, 2, 4, 10, 17};
    auto rowv = rnd((size_t) n_rows * W), w = rnd((size_t) T * K, 0.3f), base = rnd((size_t) T * W);
    float *dr = dev(rowv), *dw = dev(w), *dout = dev(base);
    int32_t *dtok = nullptr, *dpair = nullptr;
    cudaMalloc((void**) &dtok, sizeof tok_h);
    cudaMalloc((void**) &dpair, sizeof pair_h);
    cudaMemcpy(dtok, tok_h, sizeof tok_h, cudaMemcpyHostToDevice);
    cudaMemcpy(dpair, pair_h, sizeof pair_h, cudaMemcpyHostToDevice);
    for (const auto& [r0, n] : {std::make_pair(0, 4), std::make_pair(4, 3), std::make_pair(7, 4)})
        scatter_rows_add(dr + (size_t) r0 * W, dtok + r0, dpair + r0, dw, n, W, dout, nullptr);
    std::vector<double> sref(base.begin(), base.end());
    for (int r = 0; r < n_rows; ++r)
        for (int i = 0; i < W; ++i) sref[(size_t) tok_h[r] * W + i] += (double) w[(size_t) pair_h[r]] * rowv[(size_t) r * W + i];
    report("scatter_rows_add 3 experts into 6 tokens", host(dout, sref.size()), sref, 1e-6);
    cudaFree(dtok);
    cudaFree(dpair);
    for (float* q : {du, dt, dh, dr, dw, dout}) cudaFree(q);
    cudaFree(db);
}

// moe_plan's tally: the (row, slot) pairs of each expert, or 1 for each expert of the call (the host path's unit)
void check_plan_tally() {
    constexpr int NE = 8, rows = 4, k = 2;
    const int32_t ids_h[rows * k] = {1, 2, 1, 2, 1, 3, 1, 3};
    std::vector<unsigned long long> tab_h(NE, 64ull);   // on the card: any nonzero address, the plan only copies it
    int32_t *ids = nullptr, *ints = nullptr;
    unsigned long long *tab = nullptr, *ptr = nullptr;
    uint32_t* tally = nullptr;
    cudaMalloc((void**) &ids, sizeof ids_h);
    cudaMalloc((void**) &ints, (4 * rows * k + 3) * sizeof(int32_t));
    cudaMalloc((void**) &tab, NE * sizeof(unsigned long long));
    cudaMalloc((void**) &ptr, rows * k * sizeof(unsigned long long));
    cudaMalloc((void**) &tally, NE * sizeof(uint32_t));
    cudaMemcpy(ids, ids_h, sizeof ids_h, cudaMemcpyHostToDevice);
    cudaMemcpy(tab, tab_h.data(), NE * sizeof(unsigned long long), cudaMemcpyHostToDevice);
    int32_t *start = ints, *ng = start + rows * k + 2, *dst = ng + 1, *tok = dst + rows * k;
    for (const bool once : {false, true}) {
        cudaMemset(tally, 0, NE * sizeof(uint32_t));
        basalt::kernels::moe_plan(ids, rows, k, NE, tab, ptr, start, ng, dst, tok, nullptr, tally, nullptr, nullptr, once);
        uint32_t got[NE] = {};
        cudaDeviceSynchronize();
        cudaMemcpy(got, tally, sizeof got, cudaMemcpyDeviceToHost);
        const uint32_t want[NE] = {0, once ? 1u : 4u, once ? 1u : 2u, once ? 1u : 2u};
        const bool ok = std::equal(got, got + NE, want);
        std::printf("%-44s %s\n", once ? "moe_plan tally, once an expert" : "moe_plan tally, a pair each", ok ? "ok" : "FAIL");
        failures += !ok;
    }
    for (void* p : {(void*) ids, (void*) ints, (void*) tab, (void*) ptr, (void*) tally}) cudaFree(p);
}
}  // namespace

int main() {
    check_conv();
    check_scan(6, 128, 64, 128);
    check_scan(37, 128, 64, 128);
    check_scan(37, 16, 40, 64);   // a head's last block holds fewer than 32 channels
    check_scan(20, 16, 8, 256);
    check_norm();
    check_attn(Attn::Decode, 3, 37);
    check_attn(Attn::Decode, 8, 4000);   // rows of many chunks
    check_attn_window(5000);
    check_attn(Attn::Other, 3, 37, 6, 2);      // 3 query heads a KV head
    check_attn(Attn::Other, 8, 600, 40, 8);    // 5
    check_attn(Attn::Other, 2, 300, 64, 8);    // more query heads than the shared kernel takes
    check_attn(Attn::Prompt, 16, 0);
    check_attn(Attn::Prompt, 67, 37);
    check_attn(Attn::Prompt, 512, 1500);
    check_relu2_and_sum();
    check_router();
    check_prompt_kernels();
    check_plan_tally();
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("cuda: %s  FAIL\n", cudaGetErrorString(e));
        ++failures;
    }
    std::printf("nemotronh_ops_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
