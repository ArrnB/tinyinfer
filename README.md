# tinyinfer

[![ci](https://github.com/ArrnB/tinyinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/ArrnB/tinyinfer/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A CNN inference engine written from scratch in C++17, with no dependencies (OpenMP optional).
A network is trained in PyTorch, exported to a small binary format, and run by tinyinfer.
Its outputs match PyTorch to within 4 × 10⁻⁷, and on this model it runs **2.3× faster than
PyTorch for single images** and about 1.4× faster for batches of 64.

![Benchmark](docs/benchmark.png)

| | |
|---|---|
| **Model** | LeNet-style CNN, 206,922 parameters (2 × conv-BN-ReLU-pool, 2 linear layers) |
| **MNIST test accuracy** | 99.28% in PyTorch, 99.28% in tinyinfer (same 9,928 / 10,000 images correct) |
| **Max difference from PyTorch** | 3.8 × 10⁻⁷ relative, across 13 reference cases |
| **Single image, 1 thread** | 0.165 ms (PyTorch 0.375 ms) |
| **Batch of 64, 6 threads** | 2.0 ms (PyTorch 2.8 ms) |

Full numbers and method: [docs/benchmarks.md](docs/benchmarks.md).
Those numbers use GCC 15. Built with Clang 21, the same code runs a single image in
0.141 ms, and a batch of 64 in 7.6 ms on one thread.

## How it works

```
PyTorch (python/)                         tinyinfer (C++)
─────────────────                         ───────────────────────────────────────────────
train.py ──► nn.Sequential ──► tinf.py ──► Model::load ──► optimize() ──► forward()
                                .tinf         │               │               │
                                              │  fold BN into conv weights    │  im2col + GEMM
                                              │  fuse ReLU into conv/linear   │  4×16 register-tiled
                                              ▼                               ▼  micro-kernel, OpenMP
                                         7 layers instead of 12           logits
```

**Layers:** Conv2d (any kernel size, stride, zero padding), BatchNorm2d, ReLU, MaxPool2d,
Flatten, Linear. Each has a naive reference implementation and a fast one.

**Convolution as matrix multiplication (im2col).** Every 3×3 patch of the input is copied
into a column, so a whole convolution becomes one matrix product:
`out[32, 196] = W[32, 144] × cols[144, 196]`. That turns a 6-deep loop with scattered
memory access into one well-understood kernel to optimise.

**GEMM micro-kernel.** Each call computes a 4×16 tile of the output and keeps it in 8 AVX
registers for the whole inner dimension, so the output is written once instead of
once per multiply. It's written with GCC/Clang vector extensions rather than x86 intrinsics,
so it isn't tied to x86 (not yet tested on ARM).

**Graph optimisation.** `Model::optimize()` rewrites the network after loading:
- *BatchNorm folding*: in inference BatchNorm is an affine map per channel, so it is merged
  into the preceding convolution: `w' = w·γ/√(σ²+ε)`, `b' = (b−μ)·γ/√(σ²+ε) + β`.
- *ReLU fusion*: the activation is applied while the conv/linear output is being written.

Both remove full passes over memory: 12 layers become 7.

## Optimisation log

Each step was measured and kept only if it helped. Single image, 1 thread, i7-10750H.
These are single runs taken during development; the final row matches the benchmark table.

| Step | Total | 2nd conv | What changed |
|---|---:|---:|---|
| Naive loops | 2.26 ms | – | Reference implementation |
| im2col + cache-blocked GEMM | 0.284 ms | 0.185 ms | Convolution becomes matrix multiplication, `i-k-j` loop order vectorises |
| 4×16 register tile | 0.221 ms | 0.128 ms | Output tile accumulated across all of K |
| Explicit vector types | 0.203 ms | 0.109 ms | `objdump` showed GCC had **spilled the `float acc[4][16]` tile to the stack** (every FMA read memory). `vector_size(32)` types keep it in registers. |
| Pad edge columns | 0.167 ms | 0.088 ms | 196 = 12×16 + 4: the last 4 columns ran in a scalar loop costing ~20% of the conv. Now copied into a padded tile and run through the vector kernel. |

Batch of 64:

| Step | 1 thread | 6 threads |
|---|---:|---:|
| Final build with graph optimisation switched off (`--no-opt`) | 11.5 ms | 5.7 ms |
| BN folding + ReLU fusion, pooling still single-threaded | 7.8 ms | 3.1 ms |
| Parallel max-pooling, BatchNorm and ReLU | 7.8 ms | **2.0 ms** |

Folding and fusion matter at batch 64 but not at batch 1. At batch 1 the activations fit in
cache, so the extra passes are cheap; at batch 64 they are megabytes each. Parallel pooling
came from `tinyinfer profile`: with 6 threads, the single-threaded max-pooling layers had
grown to 30% of the run time.

## Correctness

`tests/` compares tinyinfer against PyTorch on 13 cases: every layer on its own, with odd
sizes, strides and padding (e.g. 5×5 conv with stride 2 on a 13×11 input, 3×3 pooling over an
odd-sized input), BatchNorm with random running statistics, a randomly initialised full network,
and the trained network on 64 real test images. Each case runs through the naive path, the fast
path, and the fast path after graph optimisation (39 comparisons), plus GEMM sizes that
straddle the tile boundaries.

CI runs the suite three ways: GCC with OpenMP, Clang without OpenMP, and a Debug build under
AddressSanitizer + UndefinedBehaviorSanitizer, all with `-Werror`.

## Quick start

Needs a C++17 compiler, CMake ≥ 3.16 and Python 3.10+ (Python only for training and benchmarks).

```bash
# Build and test (the trained model and test fixtures are in the repo)
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure
./build/tinyinfer info --model models/mnist_cnn.tinf

# Train (or retrain) and export the MNIST test set (about 2 minutes on a laptop CPU)
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/pip install numpy matplotlib
.venv/bin/python python/train.py          # --dataset fashion for Fashion-MNIST

# Evaluate, benchmark, profile
./build/tinyinfer eval    --model models/mnist_cnn.tinf --data data/mnist_test.tids --batch 100
./build/tinyinfer bench   --model models/mnist_cnn.tinf --data data/mnist_test.tids --batch 64 --threads 6
./build/tinyinfer profile --model models/mnist_cnn.tinf --data data/mnist_test.tids --batch 64
./build/tinyinfer bench   ... --impl naive --no-opt        # reference path, no graph optimisation

# Regenerate reference fixtures / the benchmark table and chart
.venv/bin/python python/make_fixtures.py
.venv/bin/python scripts/benchmark.py
```

`profile` prints time per layer:

```
Conv2d(1->16, k=3, stride=1, pad=1) +ReLU   0.0182 ms   10.6%
MaxPool2d(k=2, stride=2)                   0.0140 ms    8.2%
Conv2d(16->32, k=3, stride=1, pad=1) +ReLU   0.0753 ms   44.0%
MaxPool2d(k=2, stride=2)                   0.0080 ms    4.7%
Flatten                                    0.0004 ms    0.3%
Linear(1568->128) +ReLU                    0.0537 ms   31.4%
Linear(128->10)                            0.0015 ms    0.9%
total                                      0.1711 ms
```

## Layout

```
include/tinyinfer/   tensor.hpp, layers.hpp, model.hpp, gemm.hpp
src/                 tensor.cpp, layers.cpp (naive + fast kernels), model.cpp (loader, optimiser), gemm.cpp
tools/main.cpp       CLI: info / eval / bench / profile
tests/               test_main.cpp + PyTorch reference fixtures
python/              net.py (model), train.py, tinf.py (exporter), make_fixtures.py, bench_torch.py
scripts/benchmark.py runs every engine and setting, writes docs/benchmarks.md + chart
docs/FORMAT.md       binary file formats
```

## Limitations, honestly

- **The model is small, and that favours tinyinfer.** At this size a lot of PyTorch's time
  goes on per-operator dispatch, which tinyinfer doesn't have. On large networks PyTorch's
  oneDNN kernels (packed panels, AVX-512, Winograd) would win; tinyinfer's GEMM reaches
  roughly 20 GFLOP/s on one core, well below this CPU's peak.
- Sequential networks only, float32 only, NCHW only. No dilation, groups or padding modes
  other than zeros. The exporter raises an error on anything unsupported rather than producing a
  file the engine would misread.
- Little-endian hosts only (x86, ARM).

## Next steps

- int8 post-training quantisation, measuring the accuracy cost against the speed-up
- `ConvTranspose2d`, to run the DCGAN generator from my Taylor & Francis chapter
  (*AI Image Enhancer*, Ch. 18) in C++
- Pack B panels once per GEMM (instead of reading them strided) to close more of the gap to peak
- Benchmark on ARM (Raspberry Pi), where the vector-extension kernel should compile unchanged

## License

MIT
