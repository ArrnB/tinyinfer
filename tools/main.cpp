// tinyinfer command-line tool.
//
//   tinyinfer info  --model M
//   tinyinfer eval  --model M --data D [--impl naive|fast] [--no-opt] [--threads T] [--batch B]
//   tinyinfer bench --model M --data D [--impl naive|fast] [--no-opt] [--threads T] [--batch B]
//                   [--seconds S] [--json]
//   tinyinfer profile --model M --data D [same options]   (time per layer)

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "tinyinfer/model.hpp"

namespace {

struct Args {
    std::string cmd, model, data, impl = "fast";
    bool opt = true, json = false;
    int threads = 1, batch = 1;
    double seconds = 2.0;
};

[[noreturn]] void usage() {
    std::cerr << "usage: tinyinfer {info|eval|bench|profile} --model FILE [--data FILE] [--impl naive|fast]\n"
                 "                 [--no-opt] [--threads N] [--batch N] [--seconds S] [--json]\n";
    std::exit(2);
}

Args parse(int argc, char** argv) {
    if (argc < 2) usage();
    Args a;
    a.cmd = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (k == "--model") a.model = val();
        else if (k == "--data") a.data = val();
        else if (k == "--impl") a.impl = val();
        else if (k == "--no-opt") a.opt = false;
        else if (k == "--json") a.json = true;
        else if (k == "--threads") a.threads = std::stoi(val());
        else if (k == "--batch") a.batch = std::stoi(val());
        else if (k == "--seconds") a.seconds = std::stod(val());
        else usage();
    }
    if (a.model.empty() || (a.impl != "naive" && a.impl != "fast") || a.threads < 1 || a.batch < 1) usage();
    if (a.cmd != "info" && a.data.empty()) usage();
    return a;
}

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
#ifdef _OPENMP
        omp_set_num_threads(a.threads);
#else
        if (a.threads > 1) std::cerr << "warning: built without OpenMP, --threads ignored\n";
#endif
        ti::Model model = ti::Model::load(a.model);
        const int removed = a.opt ? model.optimize() : 0;
        const ti::Impl impl = a.impl == "naive" ? ti::Impl::Naive : ti::Impl::Fast;

        if (a.cmd == "info") {
            std::cout << model.summary() << "\n";
            if (a.opt) std::cout << "optimisation removed " << removed << " layers\n";
            return 0;
        }

        const ti::Dataset ds = ti::Dataset::load(a.data);

        if (a.cmd == "eval") {
            int correct = 0;
            const auto t0 = Clock::now();
            for (int s = 0; s < ds.n; s += a.batch) {
                const int cnt = std::min(a.batch, ds.n - s);
                const auto pred = ti::argmax_rows(model.forward(ds.batch(s, cnt, model.norm_mean, model.norm_std), impl));
                for (int i = 0; i < cnt; ++i) correct += pred[i] == ds.labels[s + i];
            }
            const double t = secs(t0, Clock::now());
            std::printf("accuracy %.2f%% (%d/%d)  time %.3fs  %.0f images/s\n", 100.0 * correct / ds.n, correct, ds.n,
                        t, ds.n / t);
            return 0;
        }

        if (a.cmd == "profile") {
            // Time each layer separately over the first `--batch` images.
            const ti::Tensor x0 = ds.batch(0, std::min(a.batch, ds.n), model.norm_mean, model.norm_std);
            std::vector<double> per(model.layers.size(), 0.0);
            int runs = 0;
            const auto start = Clock::now();
            while (secs(start, Clock::now()) < a.seconds || runs < 5) {
                ti::Tensor cur = x0;
                for (size_t i = 0; i < model.layers.size(); ++i) {
                    const auto t0 = Clock::now();
                    cur = model.layers[i]->forward(cur, impl);
                    per[i] += secs(t0, Clock::now());
                }
                ++runs;
            }
            double total = 0;
            for (double v : per) total += v;
            for (size_t i = 0; i < per.size(); ++i)
                std::printf("%-40s %8.4f ms  %5.1f%%\n", model.layers[i]->describe().c_str(), per[i] / runs * 1e3,
                            100.0 * per[i] / total);
            std::printf("%-40s %8.4f ms\n", "total", total / runs * 1e3);
            return 0;
        }

        if (a.cmd == "bench") {
            // Pre-build every batch so the timing covers inference only.
            std::vector<ti::Tensor> batches;
            for (int s = 0; s + a.batch <= ds.n && batches.size() < 64; s += a.batch)
                batches.push_back(ds.batch(s, a.batch, model.norm_mean, model.norm_std));
            if (batches.empty()) throw std::runtime_error("dataset smaller than batch size");

            for (int i = 0; i < 3; ++i) model.forward(batches[i % batches.size()], impl);  // warm-up

            std::vector<double> lat;
            const auto start = Clock::now();
            while (secs(start, Clock::now()) < a.seconds || lat.size() < 5) {
                const auto t0 = Clock::now();
                model.forward(batches[lat.size() % batches.size()], impl);
                lat.push_back(secs(t0, Clock::now()));
            }
            std::sort(lat.begin(), lat.end());
            const double median = lat[lat.size() / 2];
            const double ips = a.batch / median;
            if (a.json)
                std::printf(
                    "{\"engine\": \"tinyinfer-%s%s\", \"batch\": %d, \"threads\": %d, \"median_ms\": %.4f, "
                    "\"images_per_s\": %.1f, \"runs\": %zu}\n",
                    a.impl.c_str(), a.opt ? "" : "-noopt", a.batch, a.threads, median * 1e3, ips, lat.size());
            else
                std::printf("impl=%s opt=%d batch=%d threads=%d  median %.3f ms/batch  %.0f images/s  (%zu runs)\n",
                            a.impl.c_str(), a.opt, a.batch, a.threads, median * 1e3, ips, lat.size());
            return 0;
        }
        usage();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
