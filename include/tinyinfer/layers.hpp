#pragma once

#include <string>
#include <vector>

#include "tinyinfer/tensor.hpp"

namespace ti {

// Naive: textbook loops, the reference implementation.
// Fast:  im2col + blocked GEMM for convolutions, GEMM for linear layers.
enum class Impl { Naive, Fast };

enum class LayerType : unsigned { Conv2d = 1, BatchNorm2d = 2, ReLU = 3, MaxPool2d = 4, Flatten = 5, Linear = 6 };

struct Layer {
    virtual ~Layer() = default;
    virtual LayerType type() const = 0;
    virtual Tensor forward(const Tensor& x, Impl impl) const = 0;
    virtual std::string describe() const = 0;
};

struct Conv2d : Layer {
    int in_c = 0, out_c = 0, k = 0, stride = 1, pad = 0;
    std::vector<float> w;  // [out_c, in_c, k, k]
    std::vector<float> b;  // [out_c]
    bool fused_relu = false;

    LayerType type() const override { return LayerType::Conv2d; }
    Tensor forward(const Tensor& x, Impl impl) const override;
    std::string describe() const override;
};

struct BatchNorm2d : Layer {
    int c = 0;
    float eps = 1e-5f;
    std::vector<float> gamma, beta, mean, var;

    LayerType type() const override { return LayerType::BatchNorm2d; }
    Tensor forward(const Tensor& x, Impl impl) const override;
    std::string describe() const override;
};

struct ReLU : Layer {
    LayerType type() const override { return LayerType::ReLU; }
    Tensor forward(const Tensor& x, Impl impl) const override;
    std::string describe() const override { return "ReLU"; }
};

struct MaxPool2d : Layer {
    int k = 2, stride = 2;

    LayerType type() const override { return LayerType::MaxPool2d; }
    Tensor forward(const Tensor& x, Impl impl) const override;
    std::string describe() const override;
};

struct Flatten : Layer {
    LayerType type() const override { return LayerType::Flatten; }
    Tensor forward(const Tensor& x, Impl impl) const override;
    std::string describe() const override { return "Flatten"; }
};

struct Linear : Layer {
    int in = 0, out = 0;
    std::vector<float> w;   // [out, in] as stored by PyTorch
    std::vector<float> wt;  // [in, out] transposed copy for the GEMM path
    std::vector<float> b;   // [out]
    bool fused_relu = false;

    LayerType type() const override { return LayerType::Linear; }
    Tensor forward(const Tensor& x, Impl impl) const override;
    std::string describe() const override;
};

}  // namespace ti
