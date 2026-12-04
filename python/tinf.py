"""Writers for the tinyinfer file formats (see docs/FORMAT.md).

All values are little-endian. Only nn.Sequential models built from the layer
types below can be exported; anything else raises rather than silently
producing a file the C++ engine would misread.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

CONV2D, BATCHNORM2D, RELU, MAXPOOL2D, FLATTEN, LINEAR = 1, 2, 3, 4, 5, 6


def _f32(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()


def _int(v) -> int:
    """PyTorch stores some hyper-parameters as tuples; we only support square ones."""
    if isinstance(v, tuple):
        if len(set(v)) != 1:
            raise ValueError(f"non-square parameter {v} is not supported")
        v = v[0]
    return int(v)


def _layer_bytes(m: nn.Module) -> bytes:
    if isinstance(m, nn.Conv2d):
        if m.groups != 1 or _int(m.dilation) != 1 or m.padding_mode != "zeros":
            raise ValueError(f"unsupported Conv2d options: {m}")
        bias = m.bias if m.bias is not None else torch.zeros(m.out_channels)
        head = struct.pack(
            "<6I", CONV2D, m.in_channels, m.out_channels, _int(m.kernel_size), _int(m.stride), _int(m.padding)
        )
        return head + _f32(m.weight) + _f32(bias)
    if isinstance(m, nn.BatchNorm2d):
        return (
            struct.pack("<2If", BATCHNORM2D, m.num_features, m.eps)
            + _f32(m.weight)
            + _f32(m.bias)
            + _f32(m.running_mean)
            + _f32(m.running_var)
        )
    if isinstance(m, nn.ReLU):
        return struct.pack("<I", RELU)
    if isinstance(m, nn.MaxPool2d):
        stride = m.stride if m.stride is not None else m.kernel_size
        if _int(m.padding) != 0 or _int(m.dilation) != 1 or m.ceil_mode:
            raise ValueError(f"unsupported MaxPool2d options: {m}")
        return struct.pack("<3I", MAXPOOL2D, _int(m.kernel_size), _int(stride))
    if isinstance(m, nn.Flatten):
        return struct.pack("<I", FLATTEN)
    if isinstance(m, nn.Linear):
        bias = m.bias if m.bias is not None else torch.zeros(m.out_features)
        return struct.pack("<3I", LINEAR, m.in_features, m.out_features) + _f32(m.weight) + _f32(bias)
    raise TypeError(f"cannot export layer {type(m).__name__}")


def write_model(
    model: nn.Sequential, path: str | Path, in_shape: tuple[int, int, int], mean: float = 0.0, std: float = 1.0
) -> None:
    layers = list(model)
    with open(path, "wb") as f:
        f.write(b"TINF")
        f.write(struct.pack("<I2f3I", 1, mean, std, *in_shape))
        f.write(struct.pack("<I", len(layers)))
        for m in layers:
            f.write(_layer_bytes(m))


def write_tensor(path: str | Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().contiguous().numpy().astype("<f4")
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{1 + arr.ndim}I", arr.ndim, *arr.shape))
        f.write(arr.tobytes())


def write_dataset(path: str | Path, images: np.ndarray, labels: np.ndarray) -> None:
    """images: uint8 [n, h, w]; labels: uint8 [n]."""
    images = np.ascontiguousarray(images, dtype=np.uint8)
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    n, h, w = images.shape
    with open(path, "wb") as f:
        f.write(b"TIDS")
        f.write(struct.pack("<3I", n, h, w))
        f.write(images.tobytes())
        f.write(labels.tobytes())
