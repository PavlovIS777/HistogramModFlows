"""Compare exact RGB histograms before and after the authors' preprocessing."""

import argparse
import csv
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


def hist(p):
    r, g, b = (p.reshape(-1, 3) >> 4).T
    return np.bincount((r.astype(np.int32) * 16 + g) * 16 + b, minlength=4096) / len(r)


def audit(n, out):
    out.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with (
        zipfile.ZipFile("data/train.zip") as src,
        zipfile.ZipFile("data/div2k528.zip") as pack,
    ):
        for i in range(1, n + 1):
            with (
                src.open(f"DIV2K_train_HR/{i:04d}.png") as file,
                Image.open(file) as im,
            ):
                full = np.asarray(im.convert("RGB")).reshape(-1, 3)
            small = np.frombuffer(
                pack.read(f"rgb/{i:04d}.bin"), dtype=np.uint8
            ).reshape(-1, 3)
            sample = full[
                np.random.default_rng(42 + i).choice(
                    len(full), len(small), replace=False
                )
            ]
            ref = hist(full)
            row = {"id": i}
            for name, colors in [("resize", small), ("sample", sample)]:
                h = hist(colors)
                row[name + "_tv"] = 0.5 * np.abs(h - ref).sum()
                row[name + "_hellinger"] = np.linalg.norm(
                    np.sqrt(h) - np.sqrt(ref)
                ) / np.sqrt(2)
            rows.append(row)
    with out.open("w", newline="", encoding="utf8") as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for key in list(rows[0])[1:]:
        data = [r[key] for r in rows]
        print(key, "mean", np.mean(data), "median", np.median(data), "max", max(data))
    print("sample better", sum(r["sample_tv"] < r["resize_tv"] for r in rows), "/", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=800)
    p.add_argument("--out", type=Path, default=Path("results/resize_audit.csv"))
    a = p.parse_args()
    if not 1 <= a.count <= 800:
        p.error("Expected 1..800 images")
    audit(a.count, a.out)
