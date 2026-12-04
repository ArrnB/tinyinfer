// Compares tinyinfer against PyTorch reference outputs.
//
// Each line of fixtures/manifest.txt names a case directory holding
//   model.tinf    - a one-layer (or full) network exported from PyTorch
//   input.bin     - the input tensor
//   expected.bin  - PyTorch's output for that input
// Every case runs through the naive path, the fast path, and the fast path
// after graph optimisation (BN folding, ReLU fusion); all must match PyTorch.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "tinyinfer/gemm.hpp"
#include "tinyinfer/model.hpp"

namespace {

int failures = 0, checks = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL  %s\n", what.c_str());
    }
}

// Largest absolute difference, scaled by the magnitude of the reference so the
// tolerance means the same thing for small and large activations.
double rel_err(const ti::Tensor& got, const ti::Tensor& want) {
    double max_ref = 1.0, max_diff = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        max_ref = std::max(max_ref, std::abs(static_cast<double>(want.data[i])));
        max_diff = std::max(max_diff, std::abs(static_cast<double>(got.data[i]) - want.data[i]));
    }
    return max_diff / max_ref;
}

void run_case(const std::string& dir, const std::string& name) {
    const std::string base = dir + "/" + name + "/";
    const ti::Tensor input = ti::read_tensor(base + "input.bin");
    const ti::Tensor want = ti::read_tensor(base + "expected.bin");

    struct Variant {
        const char* label;
        ti::Impl impl;
        bool opt;
    };
    for (const Variant v : {Variant{"naive", ti::Impl::Naive, false}, Variant{"fast", ti::Impl::Fast, false},
                            Variant{"fast+opt", ti::Impl::Fast, true}}) {
        ti::Model m = ti::Model::load(base + "model.tinf");
        if (v.opt) m.optimize();
        const ti::Tensor got = m.forward(input, v.impl);
        const std::string tag = name + " [" + v.label + "]";
        if (got.shape != want.shape) {
            expect(false, tag + ": shape " + got.shape_str() + " != " + want.shape_str());
            continue;
        }
        const double err = rel_err(got, want);
        expect(err < 1e-4, tag + ": relative error " + std::to_string(err));
        std::printf("ok    %-28s err %.2e\n", tag.c_str(), err);
    }
}

void test_gemm() {
    // Odd sizes that straddle the block boundaries.
    for (const auto& [M, N, K] : std::vector<std::array<int, 3>>{{1, 1, 1}, {3, 517, 129}, {33, 70, 300}, {64, 1, 9}}) {
        std::vector<float> A(static_cast<size_t>(M) * K), B(static_cast<size_t>(K) * N), C(static_cast<size_t>(M) * N);
        for (size_t i = 0; i < A.size(); ++i) A[i] = std::sin(0.37f * i);
        for (size_t i = 0; i < B.size(); ++i) B[i] = std::cos(0.11f * i);
        ti::gemm(M, N, K, A.data(), B.data(), C.data());
        double worst = 0;
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                double ref = 0;
                for (int k = 0; k < K; ++k) ref += static_cast<double>(A[i * K + k]) * B[static_cast<size_t>(k) * N + j];
                worst = std::max(worst, std::abs(ref - C[static_cast<size_t>(i) * N + j]));
            }
        const std::string tag = "gemm " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        expect(worst < 1e-3, tag + ": max error " + std::to_string(worst));
        std::printf("ok    %-28s err %.2e\n", tag.c_str(), worst);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: tinyinfer_tests FIXTURE_DIR\n");
        return 2;
    }
    const std::string dir = argv[1];
    test_gemm();

    std::ifstream manifest(dir + "/manifest.txt");
    if (!manifest) {
        std::fprintf(stderr, "missing %s/manifest.txt (run python/make_fixtures.py)\n", dir.c_str());
        return 2;
    }
    std::string name;
    while (std::getline(manifest, name)) {
        if (name.empty()) continue;
        try {
            run_case(dir, name);
        } catch (const std::exception& e) {
            expect(false, name + ": " + e.what());
        }
    }

    // Malformed files must raise, not crash.
    try {
        ti::Model::load(dir + "/manifest.txt");
        expect(false, "loading a non-model file should throw");
    } catch (const std::runtime_error&) {
        expect(true, "");
    }

    std::printf("\n%d/%d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
