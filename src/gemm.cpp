#include "tinyinfer/gemm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ti {

namespace {

// 8 floats in one SIMD register (AVX ymm on x86, a pair of NEON/SSE registers
// elsewhere). GCC/Clang vector extensions: portable, no intrinsics.
typedef float v8f __attribute__((vector_size(32)));

// Vectors are passed by reference: returning a 32-byte vector by value warns
// (and changes the ABI) when AVX is not enabled, e.g. in portable CI builds.
inline void load8(v8f& v, const float* p) { std::memcpy(&v, p, sizeof v); }  // one unaligned load
inline void store8(float* p, const v8f& v) { std::memcpy(p, &v, sizeof v); }

// Register tile: each micro-kernel call computes an MR x NR block of C and keeps
// it in registers for the whole K loop (4 rows x 2 vectors = 8 ymm registers),
// so C is written once instead of once per k. A plain float acc[4][16] array
// was spilled to the stack by GCC 15; explicit vector types fix that.
constexpr int NR = 16;
constexpr int MR = 4;

template <int R>
void micro_kernel(int K, int N, const float* __restrict A, int lda, const float* __restrict B,
                         float* __restrict C) {
    v8f acc0[R], acc1[R];
    for (int r = 0; r < R; ++r) acc0[r] = acc1[r] = v8f{};
    for (int k = 0; k < K; ++k) {
        const float* __restrict b = B + static_cast<size_t>(k) * N;
        v8f b0, b1;
        load8(b0, b);
        load8(b1, b + 8);
        for (int r = 0; r < R; ++r) {
            const float a = A[static_cast<size_t>(r) * lda + k];
            acc0[r] += a * b0;
            acc1[r] += a * b1;
        }
    }
    for (int r = 0; r < R; ++r) {
        store8(C + static_cast<size_t>(r) * N, acc0[r]);
        store8(C + static_cast<size_t>(r) * N + 8, acc1[r]);
    }
}

template <int R>
void micro_kernel(int K, int N, const float* __restrict A, int lda, const float* __restrict B, float* __restrict C);

inline void run_tile(int rows, int K, int N, const float* a, int lda, const float* b, float* c) {
    switch (rows) {
        case 4: micro_kernel<4>(K, N, a, lda, b, c); break;
        case 3: micro_kernel<3>(K, N, a, lda, b, c); break;
        case 2: micro_kernel<2>(K, N, a, lda, b, c); break;
        default: micro_kernel<1>(K, N, a, lda, b, c); break;
    }
}

// Leftover columns (N % NR): copy them into a zero-padded K x NR panel so the
// vector kernel can run on it, then copy back only the real columns. A scalar
// loop here cost ~20% of a 196-column convolution.
inline void edge_tile(int rows, int cols, int K, int N, const float* A, int lda, const float* B, float* C) {
    thread_local std::vector<float> panel;
    panel.assign(static_cast<size_t>(K) * NR, 0.0f);
    for (int k = 0; k < K; ++k)
        std::memcpy(&panel[static_cast<size_t>(k) * NR], B + static_cast<size_t>(k) * N, cols * sizeof(float));
    float out[MR * NR];
    run_tile(rows, K, NR, A, lda, panel.data(), out);
    for (int r = 0; r < rows; ++r) std::memcpy(C + static_cast<size_t>(r) * N, out + r * NR, cols * sizeof(float));
}

}  // namespace

void gemm(int M, int N, int K, const float* __restrict A, const float* __restrict B, float* __restrict C) {
    const int row_tiles = (M + MR - 1) / MR;
    const int col_tiles = (N + NR - 1) / NR;
    const int tiles = row_tiles * col_tiles;

    // Only parallelise big products, and never from inside another parallel
    // region (the conv layer already splits work across images).
    const bool big = static_cast<long long>(M) * N * K > (1LL << 18);
#ifdef _OPENMP
    const bool par = big && !omp_in_parallel() && tiles > 1;
#else
    const bool par = false;
    (void)big;
    (void)par;
#endif

#pragma omp parallel for schedule(static) if (par)
    for (int t = 0; t < tiles; ++t) {
        const int i0 = (t / col_tiles) * MR;
        const int j0 = (t % col_tiles) * NR;
        const int rows = std::min(MR, M - i0);
        const int cols = std::min(NR, N - j0);
        const float* a = A + static_cast<size_t>(i0) * K;
        const float* b = B + j0;
        float* c = C + static_cast<size_t>(i0) * N + j0;
        if (cols < NR)
            edge_tile(rows, cols, K, N, a, K, b, c);
        else
            run_tile(rows, K, N, a, K, b, c);
    }
}

}  // namespace ti
