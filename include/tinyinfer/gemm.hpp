#pragma once

namespace ti {

// C[M,N] = A[M,K] * B[K,N], all row-major. C is overwritten.
// Cache-blocked over K and N; the inner loop is written so the compiler can
// vectorise it. Rows of C are split across OpenMP threads when the product is
// large enough and we are not already inside a parallel region.
void gemm(int M, int N, int K, const float* A, const float* B, float* C);

}  // namespace ti
