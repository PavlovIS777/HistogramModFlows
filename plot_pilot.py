"""Plot matched dev transfers and training stability from encoder_pilot output."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root, out):
    models = [
        ("hist16", "MLP", "#b74721"),
        ("conv16", "3D CNN", "#00776e"),
        ("b6", "B6", "#375bab"),
    ]
    if (root / "hist16_low" / "dev" / "pairs.csv").exists():
        models.append(("hist16_low", "MLP (3e−5)", "#79428a"))
    out.mkdir(exist_ok=True, parents=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    fig.suptitle(
        "DIV2K   /   800 Reflow teachers   ·   1,000 updates   ·   50 validation pairs",
        weight="bold",
    )
    for i, (kind, label, color) in enumerate(models):
        path = root / kind
        history = {}
        for line in (path / "history.jsonl").read_text().splitlines():
            h = json.loads(line)
            history[h["step"]] = h["velocity_mse"]
        steps = sorted(history)
        ax.semilogy(
            steps,
            [history[s] for s in steps],
            label=label,
            color=color,
            linestyle="--" if kind.endswith("_low") else "-",
        )
        with (path / "dev" / "pairs.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        gains = np.array([float(r["input_sw1"]) - float(r["style_sw1"]) for r in rows])
        jitter = np.random.default_rng(42).uniform(-0.2, 0.2, len(rows))
        bx.scatter(gains, i + jitter, color=color, alpha=0.42, s=16, edgecolors="none")
        bx.scatter(gains.mean(), i, color=color, edgecolors="black", marker="D", s=56)
    ax.legend(frameon=False, fontsize=9, ncols=2)
    ax.set(
        title="Training loss  ·  lower is better",
        xlabel="Optimizer update",
        ylabel="Velocity MSE over 50 updates (log scale)",
    )
    bx.axvline(0, color="#354758", linewidth=1, zorder=0)
    bx.set_yticks(range(len(models)), [m[1] for m in models])
    bx.set_ylim(len(models) - 0.5, -0.5)
    bx.set(
        title="Palette improvement  ·  higher is better",
        xlabel="Input SW1 − transfer SW1   (diamond = mean)",
    )
    for panel in [ax, bx]:
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(alpha=0.18)
        panel.set_axisbelow(True)
    fig.savefig(out / "pilot.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/encoder_pilot"))
    p.add_argument("--out", type=Path, default=Path("reports/encoder_pilot"))
    args = p.parse_args()
    plot(args.root, args.out)
