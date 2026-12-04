#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tinyinfer/layers.hpp"
#include "tinyinfer/tensor.hpp"

namespace ti {

// A sequential network loaded from a .tinf file (see docs/FORMAT.md).
struct Model {
    float norm_mean = 0.0f, norm_std = 1.0f;  // input normalisation: (x/255 - mean) / std
    int in_c = 0, in_h = 0, in_w = 0;
    std::vector<std::unique_ptr<Layer>> layers;

    static Model load(const std::string& path);

    Tensor forward(const Tensor& x, Impl impl) const;

    // Graph optimisations applied after loading:
    //  - fold BatchNorm2d into the preceding Conv2d (one fewer pass over memory)
    //  - fuse ReLU into the preceding Conv2d / Linear
    // Returns the number of layers removed.
    int optimize();

    size_t param_count() const;
    std::string summary() const;
};

// MNIST-style dataset: u8 images and labels (see docs/FORMAT.md).
struct Dataset {
    int n = 0, h = 0, w = 0;
    std::vector<uint8_t> images;  // [n, h, w]
    std::vector<uint8_t> labels;  // [n]

    static Dataset load(const std::string& path);

    // Builds a normalised [count, 1, h, w] batch starting at image `start`.
    Tensor batch(int start, int count, float mean, float std) const;
};

// Index of the largest value in each row of a [N, C] tensor.
std::vector<int> argmax_rows(const Tensor& logits);

}  // namespace ti
