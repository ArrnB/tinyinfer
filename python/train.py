"""Train the reference CNN and export it for the C++ engine.

    python python/train.py                  # MNIST, writes models/mnist_cnn.* and data/mnist_test.tids
    python python/train.py --dataset fashion
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from net import NORM, make_net
from tinf import write_dataset, write_model

ROOT = Path(__file__).resolve().parent.parent


def evaluate(net: nn.Module, loader: DataLoader) -> float:
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (net(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    mean, std = NORM[args.dataset]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((mean,), (std,))])
    cls = datasets.MNIST if args.dataset == "mnist" else datasets.FashionMNIST
    raw = ROOT / "data" / "raw"
    train_ds = cls(raw, train=True, download=True, transform=tf)
    test_ds = cls(raw, train=False, download=True, transform=tf)
    train_dl = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000)

    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.epochs * len(train_dl))
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        for x, y in train_dl:
            opt.zero_grad()
            loss_fn(net(x), y).backward()
            opt.step()
            sched.step()
        print(f"epoch {epoch}: test accuracy {evaluate(net, test_dl):.4f}  ({time.time() - t0:.0f}s)")

    net.eval()
    name = f"{args.dataset}_cnn"
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(net.state_dict(), ROOT / "models" / f"{name}.pt")
    write_model(net, ROOT / "models" / f"{name}.tinf", (1, 28, 28), mean, std)
    write_dataset(ROOT / "data" / f"{args.dataset}_test.tids", test_ds.data.numpy(), test_ds.targets.numpy())
    print(f"wrote models/{name}.tinf, models/{name}.pt and data/{args.dataset}_test.tids")


if __name__ == "__main__":
    main()
