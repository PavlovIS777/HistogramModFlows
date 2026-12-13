"""Compare two histogram pilots against published B6 or a matched training run."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw

HISTOGRAMS = ("hist16", "conv16")


def compare(root, train_b6):
    models = (*HISTOGRAMS, "b6" if train_b6 else "official_b6")
    name = "comparison" if train_b6 else "comparison_official"
    rows = []
    baseline = None
    for kind in models:
        folder = root / kind
        dev = folder / "dev"
        with (dev / "pairs.csv").open(newline="", encoding="utf8") as f:
            pairs = list(csv.DictReader(f))
        keys = [(p["content"], p["style"], p["input_sw1"]) for p in pairs]
        if len(keys) != 50 or (baseline is not None and keys != baseline):
            raise ValueError(f"Unmatched dev samples for {kind}")
        baseline = keys
        summary = json.loads((dev / "summary.json").read_text())
        status = (
            {}
            if kind == "official_b6"
            else json.loads((folder / "status.json").read_text())
        )
        wins = sum(float(p["style_sw1"]) < float(p["input_sw1"]) for p in pairs)
        rows.append(
            dict(
                model=kind,
                parameters=summary["parameters"],
                steps=status.get("step"),
                peak_mib=status.get("peak_mib"),
                improved_pairs=wins,
                **summary["mean"],
            )
        )
    with (root / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    size = 256
    grid = Image.new("RGB", (5 * size, 4 * size + 32), "#172334")
    draw = ImageDraw.Draw(grid)
    for i, label in enumerate(
        [
            "Content",
            "Style",
            "MLP 16^3",
            "3D CNN 16^3",
            "B6 (1k steps)" if train_b6 else "ModFlows B6 (published)",
        ]
    ):
        draw.text(
            (i * size + size // 2, 16), label, fill="white", anchor="mm", font_size=16
        )
    for j, (src, dst, _) in enumerate(baseline[:4]):
        y = 32 + j * size
        for i, kind in enumerate(models):
            with Image.open(
                root / kind / "dev" / f"{int(src):04d}_{int(dst):04d}.png"
            ) as strip:
                if i == 0:
                    grid.paste(strip.crop((0, 0, 2 * size, size)), (0, y))
                grid.paste(
                    strip.crop((2 * size, 0, 3 * size, size)), ((2 + i) * size, y)
                )
    grid.save(root / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/encoder_pilot"))
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--train-b6",
        action="store_true",
        help="Train B6 from scratch instead of using data/b6.pt",
    )
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if not args.report_only:
        manifest = json.loads(Path("results/bank/manifest.json").read_text())
        if len(manifest["files"]) != 800:
            raise ValueError("This pilot requires 800 teachers")
        if not args.train_b6:
            subprocess.run(
                [
                    sys.executable,
                    "evaluate_encoders.py",
                    "data/b6.pt",
                    "--device",
                    "cuda",
                    "--split",
                    "dev",
                    "--out",
                    args.out / "official_b6" / "dev",
                ],
                check=True,
            )
        for kind in (*HISTOGRAMS, "b6") if args.train_b6 else HISTOGRAMS:
            folder = args.out / kind
            print(f"Training {kind}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "train_encoder.py",
                    kind,
                    "--device",
                    "cuda",
                    "--steps",
                    "1000",
                    "--every",
                    "250",
                    "--out",
                    folder,
                    *(["--bf16"] if args.bf16 else []),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "evaluate_encoders.py",
                    folder / "encoder.pt",
                    "--device",
                    "cuda",
                    "--split",
                    "dev",
                    "--out",
                    folder / "dev",
                ],
                check=True,
            )
    compare(args.out, args.train_b6)


if __name__ == "__main__":
    main()
