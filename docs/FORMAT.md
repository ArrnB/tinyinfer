# File formats

All integers are unsigned 32-bit and all floats are IEEE-754 float32, both
little-endian. Writers live in [`python/tinf.py`](../python/tinf.py), readers in
[`src/model.cpp`](../src/model.cpp) and [`src/tensor.cpp`](../src/tensor.cpp).

## Model (`.tinf`)

```
"TINF"                     4-byte magic
u32 version                currently 1
f32 norm_mean, norm_std    input normalisation: (pixel/255 - mean) / std
u32 in_c, in_h, in_w       input shape (excluding batch)
u32 n_layers
layer[n_layers]
```

Each layer starts with a `u32` type tag:

| Tag | Layer | Fields after the tag |
|---:|---|---|
| 1 | Conv2d | `u32 in_c, out_c, k, stride, pad`, `f32 weight[out_c·in_c·k·k]`, `f32 bias[out_c]` |
| 2 | BatchNorm2d | `u32 c`, `f32 eps`, `f32 gamma[c], beta[c], running_mean[c], running_var[c]` |
| 3 | ReLU | none |
| 4 | MaxPool2d | `u32 k, stride` |
| 5 | Flatten | none |
| 6 | Linear | `u32 in, out`, `f32 weight[out·in]`, `f32 bias[out]` |

Weights are in PyTorch's own layout (`[out, in, kh, kw]` for convolutions,
`[out, in]` for linear layers), so export is a straight memory copy. The loader
rejects unknown tags, zero or implausibly large sizes, and truncated files.

## Tensor (`.bin`, test fixtures)

```
u32 ndim
u32 dims[ndim]
f32 data[prod(dims)]       row-major
```

## Dataset (`.tids`)

```
"TIDS"
u32 n, h, w
u8  images[n·h·w]
u8  labels[n]
```
