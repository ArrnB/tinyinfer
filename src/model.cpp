#include "tinyinfer/model.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ti {

namespace {

class Reader {
   public:
    explicit Reader(const std::string& path) : f_(path, std::ios::binary), path_(path) {
        if (!f_) throw std::runtime_error("cannot open " + path);
    }
    uint32_t u32() {
        uint32_t v = 0;
        read(&v, 4);
        return v;
    }
    int i32pos() {
        const uint32_t v = u32();
        if (v == 0 || v > (1u << 24)) throw std::runtime_error("implausible size field in " + path_);
        return static_cast<int>(v);
    }
    float f32() {
        float v = 0;
        read(&v, 4);
        return v;
    }
    std::vector<float> floats(size_t n) {
        std::vector<float> v(n);
        read(v.data(), n * sizeof(float));
        return v;
    }
    void read(void* dst, size_t n) {
        f_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (!f_) throw std::runtime_error("unexpected end of file: " + path_);
    }

   private:
    std::ifstream f_;
    std::string path_;
};

}  // namespace

Model Model::load(const std::string& path) {
    Reader r(path);
    char magic[4];
    r.read(magic, 4);
    if (std::memcmp(magic, "TINF", 4) != 0) throw std::runtime_error(path + " is not a .tinf model");
    const uint32_t version = r.u32();
    if (version != 1) throw std::runtime_error("unsupported .tinf version " + std::to_string(version));

    Model m;
    m.norm_mean = r.f32();
    m.norm_std = r.f32();
    m.in_c = r.i32pos();
    m.in_h = r.i32pos();
    m.in_w = r.i32pos();
    const uint32_t n_layers = r.u32();

    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto t = static_cast<LayerType>(r.u32());
        switch (t) {
            case LayerType::Conv2d: {
                auto l = std::make_unique<Conv2d>();
                l->in_c = r.i32pos();
                l->out_c = r.i32pos();
                l->k = r.i32pos();
                l->stride = r.i32pos();
                l->pad = static_cast<int>(r.u32());
                l->w = r.floats(static_cast<size_t>(l->out_c) * l->in_c * l->k * l->k);
                l->b = r.floats(l->out_c);
                m.layers.push_back(std::move(l));
                break;
            }
            case LayerType::BatchNorm2d: {
                auto l = std::make_unique<BatchNorm2d>();
                l->c = r.i32pos();
                l->eps = r.f32();
                l->gamma = r.floats(l->c);
                l->beta = r.floats(l->c);
                l->mean = r.floats(l->c);
                l->var = r.floats(l->c);
                m.layers.push_back(std::move(l));
                break;
            }
            case LayerType::ReLU:
                m.layers.push_back(std::make_unique<ReLU>());
                break;
            case LayerType::MaxPool2d: {
                auto l = std::make_unique<MaxPool2d>();
                l->k = r.i32pos();
                l->stride = r.i32pos();
                m.layers.push_back(std::move(l));
                break;
            }
            case LayerType::Flatten:
                m.layers.push_back(std::make_unique<Flatten>());
                break;
            case LayerType::Linear: {
                auto l = std::make_unique<Linear>();
                l->in = r.i32pos();
                l->out = r.i32pos();
                l->w = r.floats(static_cast<size_t>(l->out) * l->in);
                l->b = r.floats(l->out);
                l->wt.resize(l->w.size());
                for (int o = 0; o < l->out; ++o)
                    for (int j = 0; j < l->in; ++j)
                        l->wt[static_cast<size_t>(j) * l->out + o] = l->w[static_cast<size_t>(o) * l->in + j];
                m.layers.push_back(std::move(l));
                break;
            }
            default:
                throw std::runtime_error("unknown layer type " + std::to_string(static_cast<unsigned>(t)) + " in " +
                                         path);
        }
    }
    return m;
}

Tensor Model::forward(const Tensor& x, Impl impl) const {
    Tensor cur = x;
    for (const auto& l : layers) cur = l->forward(cur, impl);
    return cur;
}

int Model::optimize() {
    std::vector<std::unique_ptr<Layer>> out;
    int removed = 0;
    for (auto& l : layers) {
        Layer* prev = out.empty() ? nullptr : out.back().get();

        // Conv -> BatchNorm  =>  Conv with rescaled weights and shifted bias.
        if (l->type() == LayerType::BatchNorm2d && prev && prev->type() == LayerType::Conv2d &&
            !static_cast<Conv2d*>(prev)->fused_relu) {
            auto* conv = static_cast<Conv2d*>(prev);
            auto* bn = static_cast<BatchNorm2d*>(l.get());
            const size_t per_oc = static_cast<size_t>(conv->in_c) * conv->k * conv->k;
            for (int oc = 0; oc < conv->out_c; ++oc) {
                const float scale = bn->gamma[oc] / std::sqrt(bn->var[oc] + bn->eps);
                for (size_t i = 0; i < per_oc; ++i) conv->w[oc * per_oc + i] *= scale;
                conv->b[oc] = (conv->b[oc] - bn->mean[oc]) * scale + bn->beta[oc];
            }
            ++removed;
            continue;
        }

        // Conv/Linear -> ReLU  =>  apply ReLU while writing the output.
        if (l->type() == LayerType::ReLU && prev) {
            if (prev->type() == LayerType::Conv2d && !static_cast<Conv2d*>(prev)->fused_relu) {
                static_cast<Conv2d*>(prev)->fused_relu = true;
                ++removed;
                continue;
            }
            if (prev->type() == LayerType::Linear && !static_cast<Linear*>(prev)->fused_relu) {
                static_cast<Linear*>(prev)->fused_relu = true;
                ++removed;
                continue;
            }
        }
        out.push_back(std::move(l));
    }
    layers = std::move(out);
    return removed;
}

size_t Model::param_count() const {
    size_t n = 0;
    for (const auto& l : layers) {
        switch (l->type()) {
            case LayerType::Conv2d: {
                auto* c = static_cast<Conv2d*>(l.get());
                n += c->w.size() + c->b.size();
                break;
            }
            case LayerType::BatchNorm2d:
                n += 2 * static_cast<size_t>(static_cast<BatchNorm2d*>(l.get())->c);
                break;
            case LayerType::Linear: {
                auto* li = static_cast<Linear*>(l.get());
                n += li->w.size() + li->b.size();
                break;
            }
            default:
                break;
        }
    }
    return n;
}

std::string Model::summary() const {
    std::string s = "input [" + std::to_string(in_c) + ", " + std::to_string(in_h) + ", " + std::to_string(in_w) + "]\n";
    for (size_t i = 0; i < layers.size(); ++i) s += "  " + std::to_string(i) + ": " + layers[i]->describe() + "\n";
    s += "parameters: " + std::to_string(param_count());
    return s;
}

Dataset Dataset::load(const std::string& path) {
    Reader r(path);
    char magic[4];
    r.read(magic, 4);
    if (std::memcmp(magic, "TIDS", 4) != 0) throw std::runtime_error(path + " is not a .tids dataset");
    Dataset d;
    d.n = r.i32pos();
    d.h = r.i32pos();
    d.w = r.i32pos();
    d.images.resize(static_cast<size_t>(d.n) * d.h * d.w);
    r.read(d.images.data(), d.images.size());
    d.labels.resize(d.n);
    r.read(d.labels.data(), d.labels.size());
    return d;
}

Tensor Dataset::batch(int start, int count, float mean, float std) const {
    if (start < 0 || count <= 0 || start + count > n) throw std::runtime_error("batch out of range");
    Tensor t({count, 1, h, w});
    const size_t off = static_cast<size_t>(start) * h * w;
    for (size_t i = 0; i < t.size(); ++i) t.data[i] = (images[off + i] / 255.0f - mean) / std;
    return t;
}

std::vector<int> argmax_rows(const Tensor& logits) {
    const int N = logits.dim(0), C = logits.dim(1);
    std::vector<int> out(N);
    for (int n = 0; n < N; ++n) {
        const float* r = logits.ptr() + static_cast<size_t>(n) * C;
        int best = 0;
        for (int c = 1; c < C; ++c)
            if (r[c] > r[best]) best = c;
        out[n] = best;
    }
    return out;
}

}  // namespace ti
