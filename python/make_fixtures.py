"""Generate PyTorch reference outputs for the C++ tests (tests/fixtures/).

Each case is a tiny network with random weights (BatchNorm gets random running
statistics so folding is actually exercised), a random input, and PyTorch's
output. If models/mnist_cnn.pt exists, the trained network is added as a case
too, run on the first 64 MNIST test images.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from torch import nn

from net import NORM, make_net
from tinf import write_model, write_tensor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures"


def randomise_bn(net: nn.Module) -> None:
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            with torch.no_grad():
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)


def cases() -> dict[str, tuple[nn.Sequential, torch.Tensor]]:
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return {
        "conv_k3_s1_p1": (nn.Sequential(nn.Conv2d(3, 8, 3, padding=1)), r(2, 3, 10, 10)),
        "conv_k5_s2_p0": (nn.Sequential(nn.Conv2d(4, 6, 5, stride=2)), r(2, 4, 13, 11)),
        "conv_k1": (nn.Sequential(nn.Conv2d(8, 4, 1)), r(1, 8, 6, 6)),
        "conv_k3_s2_p2": (nn.Sequential(nn.Conv2d(2, 5, 3, stride=2, padding=2)), r(3, 2, 7, 9)),
        "batchnorm": (nn.Sequential(nn.BatchNorm2d(5)), r(2, 5, 4, 4)),
        "relu": (nn.Sequential(nn.ReLU()), r(2, 3, 5, 5)),
        "maxpool_k2": (nn.Sequential(nn.MaxPool2d(2)), r(2, 3, 8, 8)),
        "maxpool_k3_s2_odd": (nn.Sequential(nn.MaxPool2d(3, stride=2)), r(1, 2, 9, 7)),
        "linear": (nn.Sequential(nn.Flatten(), nn.Linear(48, 10)), r(4, 3, 4, 4)),
        "linear_relu_linear": (nn.Sequential(nn.Linear(20, 30), nn.ReLU(), nn.Linear(30, 5)), r(3, 20)),
        "conv_bn_relu_pool": (
            nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.BatchNorm2d(6), nn.ReLU(), nn.MaxPool2d(2)),
            r(2, 3, 8, 8),
        ),
        "random_full_net": (make_net(), r(5, 1, 28, 28)),
    }


def main() -> None:
    torch.manual_seed(0)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    all_cases = cases()
    trained = ROOT / "models" / "mnist_cnn.pt"
    if trained.exists():
        from torchvision import datasets

        net = make_net()
        net.load_state_dict(torch.load(trained, weights_only=True))
        test = datasets.MNIST(ROOT / "data" / "raw", train=False, download=True)
        mean, std = NORM["mnist"]
        x = ((test.data[:64].float() / 255.0 - mean) / std).unsqueeze(1)
        all_cases["trained_mnist_64"] = (net, x)

    names = []
    for name, (net, x) in all_cases.items():
        randomise_bn(net) if name != "trained_mnist_64" else None
        net.eval()
        with torch.no_grad():
            y = net(x)
        d = OUT / name
        d.mkdir()
        write_model(net, d / "model.tinf", tuple(x.shape[1:]) if x.dim() == 4 else (1, 1, x.shape[1]))
        write_tensor(d / "input.bin", x)
        write_tensor(d / "expected.bin", y)
        names.append(name)
        print(f"{name:22s} input {list(x.shape)} -> output {list(y.shape)}")

    (OUT / "manifest.txt").write_text("\n".join(names) + "\n")
    print(f"wrote {len(names)} cases to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
