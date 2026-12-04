"""Run every engine/setting and write docs/benchmarks.md and docs/benchmark.png.

    python scripts/benchmark.py            # needs build/tinyinfer and a trained model
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "build" / "tinyinfer"
MODEL = ["--model", str(ROOT / "models" / "mnist_cnn.tinf"), "--data", str(ROOT / "data" / "mnist_test.tids")]
SECONDS = "2"
ROUNDS = 3

ENGINES = [
    ("tinyinfer naive", ["--impl", "naive", "--no-opt"]),
    ("tinyinfer im2col+GEMM", ["--impl", "fast", "--no-opt"]),
    ("tinyinfer im2col+GEMM + fused", ["--impl", "fast"]),
    ("PyTorch", None),
]
SETTINGS = [(1, 1), (64, 1), (64, 6)]  # (batch, threads)


def run(engine_args: list[str] | None, batch: int, threads: int) -> dict:
    if engine_args is None:
        cmd = [sys.executable, str(ROOT / "python" / "bench_torch.py"), "--seconds", SECONDS]
    else:
        cmd = [str(CLI), "bench", *MODEL, *engine_args, "--json", "--seconds", SECONDS]
    cmd += ["--batch", str(batch), "--threads", str(threads)]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def main() -> None:
    # Laptop CPUs boost and throttle, so a single run can be off by 2x. Run every
    # cell ROUNDS times, interleaved, and keep the best (lowest) median.
    results: dict[tuple[str, int, int], dict] = {}
    for rnd in range(1, ROUNDS + 1):
        for batch, threads in SETTINGS:
            for name, args in ENGINES:
                r = run(args, batch, threads)
                key = (name, batch, threads)
                if key not in results or r["median_ms"] < results[key]["median_ms"]:
                    results[key] = r
                print(f"round {rnd}  {name:30s} batch {batch:3d} threads {threads}: {r['median_ms']:8.3f} ms")

    torch_version = results[("PyTorch", 1, 1)]["engine"].removeprefix("pytorch-")
    lines = [
        "# Benchmarks",
        "",
        f"CPU: {cpu_name()} ({os.cpu_count()} logical cores), {platform.system()}. "
        f"PyTorch {torch_version} (CPU build). Each cell: median latency over >= 2 s of repeated runs, best of 3 "
        "interleaved rounds (laptop CPUs boost and throttle). "
        "Inputs are pre-normalised, so only inference is timed. Lower ms is better.",
        "",
        "| Engine | " + " | ".join(f"batch {b}, {t} thread{'s' if t > 1 else ''}" for b, t in SETTINGS) + " |",
        "|---|" + "---:|" * len(SETTINGS),
    ]
    for name, _ in ENGINES:
        cells = []
        for b, t in SETTINGS:
            r = results[(name, b, t)]
            cells.append(f"{r['median_ms']:.3f} ms ({r['images_per_s']:,.0f} img/s)")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Regenerate with `python scripts/benchmark.py`.", ""]
    (ROOT / "docs" / "benchmarks.md").write_text("\n".join(lines))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(12, 3.6))
    colors = ["#b9bec7", "#7a9cc6", "#2f6db5", "#e07b39"]
    for ax, (b, t) in zip(axes, SETTINGS):
        names = [n for n, _ in ENGINES]
        vals = [results[(n, b, t)]["images_per_s"] for n in names]
        bars = ax.barh(range(len(names)), vals, color=colors)
        ax.set_yticks(range(len(names)), [n.replace("tinyinfer ", "") for n in names] if ax is not axes[0] else names)
        if ax is not axes[0]:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_title(f"batch {b}, {t} thread{'s' if t > 1 else ''}", fontsize=11)
        ax.set_xlabel("images / second (higher is better)")
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in vals], padding=3, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"MNIST CNN inference throughput on {cpu_name()}", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "benchmark.png", dpi=150)
    print("wrote docs/benchmarks.md and docs/benchmark.png")


if __name__ == "__main__":
    main()
