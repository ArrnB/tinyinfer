#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ti {

// A dense float32 tensor in row-major (NCHW for images) layout.
struct Tensor {
    std::vector<int> shape;
    std::vector<float> data;

    Tensor() = default;
    explicit Tensor(std::vector<int> s) : shape(std::move(s)), data(count(shape), 0.0f) {}

    static size_t count(const std::vector<int>& s) {
        size_t n = 1;
        for (int d : s) n *= static_cast<size_t>(d);
        return n;
    }

    size_t size() const { return data.size(); }
    int dim(size_t i) const { return shape.at(i); }
    float* ptr() { return data.data(); }
    const float* ptr() const { return data.data(); }
    std::string shape_str() const;
};

// File format: u32 ndim, u32 dims[ndim], f32 data[prod(dims)] (little-endian).
Tensor read_tensor(const std::string& path);

}  // namespace ti
