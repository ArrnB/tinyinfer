"""Benchmark the same network in PyTorch, printing one JSON line per setting.

    python python/bench_torch.py --batch 1 --threads 1
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from net import NORM, make_net

ROOT = Path(__file__).resolve().parent.parent


def load_images(path: Path, n: int) -> torch.Tensor:
    raw = path.read_bytes()
    count, h, w = np.frombuffer(raw[4:16], dtype="<u4")
    imgs = np.frombuffer(raw[16 : 16 + count * h * w], dtype=np.uint8).reshape(count, 1, h, w)[:n]
    mean, std = NORM["mnist"]
    return (torch.from_numpy(imgs.astype(np.float32)) / 255.0 - mean) / std


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seconds", type=float, default=2.0)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    net = make_net()
    net.load_state_dict(torch.load(ROOT / "models" / "mnist_cnn.pt", weights_only=True))
    net.eval()
    x = load_images(ROOT / "data" / "mnist_test.tids", 64 * args.batch)
    batches = [x[i : i + args.batch] for i in range(0, len(x) - args.batch + 1, args.batch)][:64]

    lat: list[float] = []
    with torch.inference_mode():
        for b in batches[:3]:
            net(b)  # warm-up
        start = time.perf_counter()
        while time.perf_counter() - start < args.seconds or len(lat) < 5:
            b = batches[len(lat) % len(batches)]
            t0 = time.perf_counter()
            net(b)
            lat.append(time.perf_counter() - t0)

    median = statistics.median(lat)
    print(
        json.dumps(
            {
                "engine": f"pytorch-{torch.__version__}",
                "batch": args.batch,
                "threads": args.threads,
                "median_ms": round(median * 1e3, 4),
                "images_per_s": round(args.batch / median, 1),
                "runs": len(lat),
            }
        )
    )


if __name__ == "__main__":
    main()
