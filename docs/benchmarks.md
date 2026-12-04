# Benchmarks

CPU: Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz (12 logical cores), Linux. PyTorch 2.15.0+cpu (CPU build). Each cell: median latency over >= 2 s of repeated runs, best of 3 interleaved rounds (laptop CPUs boost and throttle). Inputs are pre-normalised, so only inference is timed. Lower ms is better.

| Engine | batch 1, 1 thread | batch 64, 1 thread | batch 64, 6 threads |
|---|---:|---:|---:|
| tinyinfer naive | 2.151 ms (465 img/s) | 140.505 ms (456 img/s) | 29.114 ms (2,198 img/s) |
| tinyinfer im2col+GEMM | 0.178 ms (5,618 img/s) | 11.505 ms (5,563 img/s) | 5.747 ms (11,136 img/s) |
| tinyinfer im2col+GEMM + fused | 0.165 ms (6,052 img/s) | 7.817 ms (8,187 img/s) | 1.996 ms (32,069 img/s) |
| PyTorch | 0.375 ms (2,664 img/s) | 10.554 ms (6,064 img/s) | 2.767 ms (23,132 img/s) |

Regenerate with `python scripts/benchmark.py`.
