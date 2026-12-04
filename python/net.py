"""The network shipped with tinyinfer, plus dataset constants."""

from torch import nn

# torchvision's standard normalisation constants for each dataset.
NORM = {"mnist": (0.1307, 0.3081), "fashion": (0.2860, 0.3530)}


def make_net() -> nn.Sequential:
    """A small LeNet-style CNN: 2 conv blocks (conv-BN-ReLU-pool) and 2 linear layers."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 16 x 14 x 14
        nn.Conv2d(16, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 32 x 7 x 7
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
