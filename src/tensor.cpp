#include "tinyinfer/tensor.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace ti {

std::string Tensor::shape_str() const {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

Tensor read_tensor(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open tensor file: " + path);
    uint32_t ndim = 0;
    f.read(reinterpret_cast<char*>(&ndim), 4);
    if (!f || ndim == 0 || ndim > 8) throw std::runtime_error("bad tensor header: " + path);
    std::vector<int> shape(ndim);
    for (auto& d : shape) {
        uint32_t v = 0;
        f.read(reinterpret_cast<char*>(&v), 4);
        d = static_cast<int>(v);
    }
    Tensor t(shape);
    f.read(reinterpret_cast<char*>(t.ptr()), static_cast<std::streamsize>(t.size() * sizeof(float)));
    if (!f) throw std::runtime_error("truncated tensor file: " + path);
    return t;
}

}  // namespace ti
