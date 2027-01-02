// tests/models/nemotronh/drafter_block.cpp - one block of the DFlash 2 drafter over given inputs, for drafter_block.py,
// which computes the same block in numpy.
//
//     nemotronh_drafter_block PACK.basalt DIR
//
// DIR gives ctx.f32 (a tap's rows after the last tap's), x.f32 (the block's input rows) and logits.f32 (what stands for the
// head's logits of rows 1 ..); the program writes rows.f32 (the block's normed rows) and picks.txt (id and confidence).
#include "models/nemotronh/drafter.hpp"
#include "models/nemotronh/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {

constexpr int kFirst = 24, kRest = 16;   // the context's two commits
constexpr int32_t kAnchor = 7;

void require(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::exit(1);
}

std::vector<float> read(const std::string& path, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    require((bool) f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * sizeof(float))), "read " + path);
    return v;
}

void to_card(float* dst, const float* src, size_t n) {
    require(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "copy to the card");
}

}  // namespace

int main(int argc, char** argv) {
    require(argc == 3, "usage: nemotronh_drafter_block PACK DIR");
    const std::string pack_path = argv[1], dir = argv[2];
    core::ModelFile pack;
    std::string err;
    require(pack.open(pack_path, err) && pack.load_meta(err) && pack.register_gguf_view(err), "open pack: " + err);
    GgufFile meta(pack_path);
    models::register_builtin_models();
    const auto* adapter = model::adapter_for(meta, err);
    require(adapter != nullptr, err);
    model::LoadRequest request;
    request.paths = {pack_path};
    request.max_context = 512;
    request.sessions = 1;
    request.spec = 8;
    require(program::parse_gpu_mode("", request.gpus.mode, err), err);
    model::GpuCards::Card card;
    cudaDeviceProp props{};
    size_t free = 0, total = 0;
    require(cudaGetDeviceProperties(&props, 0) == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess, "no device");
    card.free = free;
    card.info.name = props.name;
    card.info.cc_major = props.major;
    card.info.cc_minor = props.minor;
    card.info.vram = total;
    card.label = "GPU 0";
    request.gpus.cards.push_back(card);
    model::Started started;
    const model::Result up = adapter->start(request, started);
    require(up.ok(), "start: " + up.message);
    const auto* nemotron = dynamic_cast<const models::nemotronh::NemotronModel*>(started.model.get());
    require(nemotron && nemotron->drafter_on(), "the pack has no drafter");

    models::nemotronh::Drafter drafter;
    require(drafter.open(*nemotron, err), err);
    const auto& g = nemotron->geo();
    const size_t E = (size_t) g.n_embd, V = (size_t) g.n_vocab, B = (size_t) g.draft.block, T = g.draft.taps.size();
    const std::vector<float> ctx = read(dir + "/ctx.f32", T * (kFirst + kRest) * E);
    float* rows_dev = nullptr;
    require(cudaMalloc(&rows_dev, kFirst * E * sizeof(float)) == cudaSuccess, "no memory");
    for (int from = 0, n = kFirst; from < kFirst + kRest; from += n, n = kRest) {
        for (size_t j = 0; j < T; ++j) {
            to_card(rows_dev, ctx.data() + (j * (kFirst + kRest) + (size_t) from) * E, (size_t) n * E);
            drafter.tap((int) j, rows_dev, 0, n, nullptr);
        }
        drafter.commit(from, n, nullptr);
    }
    constexpr int64_t pos = kFirst + kRest;
    require(drafter.ready(pos), "the drafter's rings do not hold the context");
    to_card(drafter.input(), read(dir + "/x.f32", B * E).data(), B * E);
    const float* rows = drafter.rows(pos, nullptr);
    std::vector<float> out((B - 1) * E);
    require(cudaMemcpy(out.data(), rows, out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "read the rows");
    to_card(drafter.logits(), read(dir + "/logits.f32", (B - 1) * V).data(), (B - 1) * V);
    drafter.pick(kAnchor, nullptr);
    require(cudaDeviceSynchronize() == cudaSuccess, "the block failed");
    std::ofstream(dir + "/rows.f32", std::ios::binary)
        .write(reinterpret_cast<const char*>(out.data()), (std::streamsize) (out.size() * sizeof(float)));
    std::ofstream text(dir + "/picks.txt");
    for (size_t t = 0; t + 1 < B; ++t) text << drafter.ids()[t] << ' ' << drafter.conf()[t] << '\n';
    require(cudaFree(rows_dev) == cudaSuccess, "free");
    return 0;
}
