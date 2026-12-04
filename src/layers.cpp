#include "tinyinfer/layers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "tinyinfer/gemm.hpp"

namespace ti {

namespace {

void check_rank(const Tensor& x, size_t rank, const char* layer) {
    if (x.shape.size() != rank)
        throw std::runtime_error(std::string(layer) + ": expected rank " + std::to_string(rank) + " input, got " +
                                 x.shape_str());
}

// Unrolls every k*k receptive field of one image into a column, so that the
// convolution becomes a single matrix product:
//   out[out_c, oh*ow] = W[out_c, in_c*k*k] * col[in_c*k*k, oh*ow]
void im2col(const float* img, int C, int H, int W, int k, int stride, int pad, int OH, int OW, float* col) {
    for (int c = 0; c < C; ++c)
        for (int kh = 0; kh < k; ++kh)
            for (int kw = 0; kw < k; ++kw) {
                float* row = col + (static_cast<size_t>(c) * k * k + kh * k + kw) * OH * OW;
                for (int oh = 0; oh < OH; ++oh) {
                    const int ih = oh * stride - pad + kh;
                    float* dst = row + static_cast<size_t>(oh) * OW;
                    if (ih < 0 || ih >= H) {
                        std::fill(dst, dst + OW, 0.0f);
                        continue;
                    }
                    const float* src = img + (static_cast<size_t>(c) * H + ih) * W;
                    for (int ow = 0; ow < OW; ++ow) {
                        const int iw = ow * stride - pad + kw;
                        dst[ow] = (iw >= 0 && iw < W) ? src[iw] : 0.0f;
                    }
                }
            }
}

}  // namespace

// ---------------------------------------------------------------- Conv2d

Tensor Conv2d::forward(const Tensor& x, Impl impl) const {
    check_rank(x, 4, "Conv2d");
    const int N = x.dim(0), C = x.dim(1), H = x.dim(2), W = x.dim(3);
    if (C != in_c) throw std::runtime_error("Conv2d: channel mismatch, input " + x.shape_str());
    const int OH = (H + 2 * pad - k) / stride + 1;
    const int OW = (W + 2 * pad - k) / stride + 1;
    Tensor y({N, out_c, OH, OW});
    const size_t in_sz = static_cast<size_t>(C) * H * W;
    const size_t out_sz = static_cast<size_t>(out_c) * OH * OW;
    const int plane = OH * OW;

    if (impl == Impl::Naive) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            const float* img = x.ptr() + n * in_sz;
            float* out = y.ptr() + n * out_sz;
            for (int oc = 0; oc < out_c; ++oc)
                for (int oh = 0; oh < OH; ++oh)
                    for (int ow = 0; ow < OW; ++ow) {
                        float s = b[oc];
                        for (int ic = 0; ic < in_c; ++ic)
                            for (int kh = 0; kh < k; ++kh) {
                                const int ih = oh * stride - pad + kh;
                                if (ih < 0 || ih >= H) continue;
                                for (int kw = 0; kw < k; ++kw) {
                                    const int iw = ow * stride - pad + kw;
                                    if (iw < 0 || iw >= W) continue;
                                    s += img[(static_cast<size_t>(ic) * H + ih) * W + iw] *
                                         w[((static_cast<size_t>(oc) * in_c + ic) * k + kh) * k + kw];
                                }
                            }
                        out[(static_cast<size_t>(oc) * OH + oh) * OW + ow] = fused_relu ? std::max(s, 0.0f) : s;
                    }
        }
        return y;
    }

    const int Kdim = in_c * k * k;
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        thread_local std::vector<float> col;
        col.resize(static_cast<size_t>(Kdim) * plane);
        im2col(x.ptr() + n * in_sz, C, H, W, k, stride, pad, OH, OW, col.data());
        float* out = y.ptr() + n * out_sz;
        gemm(out_c, plane, Kdim, w.data(), col.data(), out);
        for (int oc = 0; oc < out_c; ++oc) {
            float* p = out + static_cast<size_t>(oc) * plane;
            const float bias = b[oc];
            if (fused_relu)
                for (int i = 0; i < plane; ++i) p[i] = std::max(p[i] + bias, 0.0f);
            else
                for (int i = 0; i < plane; ++i) p[i] += bias;
        }
    }
    return y;
}

std::string Conv2d::describe() const {
    return "Conv2d(" + std::to_string(in_c) + "->" + std::to_string(out_c) + ", k=" + std::to_string(k) +
           ", stride=" + std::to_string(stride) + ", pad=" + std::to_string(pad) + ")" + (fused_relu ? " +ReLU" : "");
}

// ---------------------------------------------------------------- BatchNorm2d

Tensor BatchNorm2d::forward(const Tensor& x, Impl) const {
    check_rank(x, 4, "BatchNorm2d");
    const int N = x.dim(0), C = x.dim(1);
    if (C != c) throw std::runtime_error("BatchNorm2d: channel mismatch, input " + x.shape_str());
    const size_t plane = static_cast<size_t>(x.dim(2)) * x.dim(3);
    Tensor y(x.shape);
#pragma omp parallel for collapse(2) schedule(static) if (N * C >= 64)
    for (int n = 0; n < N; ++n)
        for (int ch = 0; ch < C; ++ch) {
            const float scale = gamma[ch] / std::sqrt(var[ch] + eps);
            const float shift = beta[ch] - mean[ch] * scale;
            const float* src = x.ptr() + (static_cast<size_t>(n) * C + ch) * plane;
            float* dst = y.ptr() + (static_cast<size_t>(n) * C + ch) * plane;
            for (size_t i = 0; i < plane; ++i) dst[i] = src[i] * scale + shift;
        }
    return y;
}

std::string BatchNorm2d::describe() const { return "BatchNorm2d(" + std::to_string(c) + ")"; }

// ---------------------------------------------------------------- ReLU

Tensor ReLU::forward(const Tensor& x, Impl) const {
    Tensor y(x.shape);
    const long long n = static_cast<long long>(x.size());
#pragma omp parallel for schedule(static) if (n >= (1 << 16))
    for (long long i = 0; i < n; ++i) y.data[i] = std::max(x.data[i], 0.0f);
    return y;
}

// ---------------------------------------------------------------- MaxPool2d

Tensor MaxPool2d::forward(const Tensor& x, Impl) const {
    check_rank(x, 4, "MaxPool2d");
    const int N = x.dim(0), C = x.dim(1), H = x.dim(2), W = x.dim(3);
    const int OH = (H - k) / stride + 1;
    const int OW = (W - k) / stride + 1;
    Tensor y({N, C, OH, OW});
#pragma omp parallel for schedule(static) if (N * C >= 64)
    for (int nc = 0; nc < N * C; ++nc) {
        const float* src = x.ptr() + static_cast<size_t>(nc) * H * W;
        float* dst = y.ptr() + static_cast<size_t>(nc) * OH * OW;
        for (int oh = 0; oh < OH; ++oh)
            for (int ow = 0; ow < OW; ++ow) {
                float m = -std::numeric_limits<float>::infinity();
                for (int kh = 0; kh < k; ++kh)
                    for (int kw = 0; kw < k; ++kw)
                        m = std::max(m, src[(oh * stride + kh) * W + ow * stride + kw]);
                dst[oh * OW + ow] = m;
            }
    }
    return y;
}

std::string MaxPool2d::describe() const {
    return "MaxPool2d(k=" + std::to_string(k) + ", stride=" + std::to_string(stride) + ")";
}

// ---------------------------------------------------------------- Flatten

Tensor Flatten::forward(const Tensor& x, Impl) const {
    Tensor y = x;
    const int N = x.dim(0);
    y.shape = {N, static_cast<int>(x.size() / static_cast<size_t>(N))};
    return y;
}

// ---------------------------------------------------------------- Linear

Tensor Linear::forward(const Tensor& x, Impl impl) const {
    check_rank(x, 2, "Linear");
    const int N = x.dim(0);
    if (x.dim(1) != in) throw std::runtime_error("Linear: feature mismatch, input " + x.shape_str());
    Tensor y({N, out});

    if (impl == Impl::Naive) {
#pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n)
            for (int o = 0; o < out; ++o) {
                float s = b[o];
                const float* xr = x.ptr() + static_cast<size_t>(n) * in;
                const float* wr = w.data() + static_cast<size_t>(o) * in;
                for (int i = 0; i < in; ++i) s += xr[i] * wr[i];
                y.data[static_cast<size_t>(n) * out + o] = fused_relu ? std::max(s, 0.0f) : s;
            }
        return y;
    }

    gemm(N, out, in, x.ptr(), wt.data(), y.ptr());
    for (int n = 0; n < N; ++n) {
        float* r = y.ptr() + static_cast<size_t>(n) * out;
        if (fused_relu)
            for (int o = 0; o < out; ++o) r[o] = std::max(r[o] + b[o], 0.0f);
        else
            for (int o = 0; o < out; ++o) r[o] += b[o];
    }
    return y;
}

std::string Linear::describe() const {
    return "Linear(" + std::to_string(in) + "->" + std::to_string(out) + ")" + (fused_relu ? " +ReLU" : "");
}

}  // namespace ti
