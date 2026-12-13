"""Build a portable lossless 528x528 RGB archive from DIV2K or a paired manifest."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import numpy as np
from prepare import check, TRAIN

N_AUTHORS = 5826
SIZE = 528


def sha(data):
    return hashlib.sha256(data).hexdigest()


def paired(csv_path, expected=N_AUTHORS):
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} image/teacher pairs, got {len(rows)}")
    for key in ["image", "weights", "image_sha256", "weights_sha256"]:
        if len({r[key] for r in rows}) != expected:
            raise ValueError(f"Duplicate {key} in manifest")
    for i, row in enumerate(rows, 1):
        files = []
        for key in ("image", "weights"):
            path = (csv_path.parent / row[key]).resolve()
            if not path.is_relative_to(csv_path.parent.resolve()):
                raise ValueError("Files must be within the manifest directory")
            data = path.read_bytes()
            if sha(data) != row[key + "_sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")
            files.append(data)
        yield row["image"], files[0], files[1]


def div2k(path):
    check(path, TRAIN)
    with zipfile.ZipFile(path) as src:
        for i in range(1, 801):
            name = f"DIV2K_train_HR/{i:04d}.png"
            yield name, src.read(name), None


def sample_pixels(im, number):
    pixels = np.asarray(im.convert("RGB")).reshape(-1, 3)
    idx = np.random.default_rng(42 + number).choice(len(pixels), SIZE**2, replace=False)
    return pixels[idx]


def write_pack(out, items, source, digest):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    if out.exists():
        raise FileExistsError(out)
    rows = []
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as dst:
        for i, (name, raw, weights) in enumerate(items, 1):
            with Image.open(io.BytesIO(raw)) as im:
                rgb = (
                    sample_pixels(im, i).tobytes()
                    if source == "DIV2K-sample"
                    else (
                        im.convert("RGB")
                        .resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                        .tobytes()
                    )
                )
            dst.writestr(f"rgb/{i:04d}.bin", rgb)
            row = dict(id=i, image=name, image_sha256=sha(raw), rgb_sha256=sha(rgb))
            if weights is not None:
                dst.writestr(f"weights/{i:04d}.pt", weights)
                row["weights_sha256"] = sha(weights)
            rows.append(row)
            if i % 100 == 0:
                print(i, flush=True)
        dst.writestr(
            "index.json",
            json.dumps(dict(source=source, source_sha256=digest, rows=rows)),
        )
    tmp.replace(out)
    print(out, len(rows), flush=True)


def upstream_manifest(root):
    images = root / "data/merged"
    weights = root / "check_points/latent_flow_merged_8195"
    files = sorted(
        p
        for p in images.rglob("*")
        if p.is_file() and p.suffix.lower() in Image.registered_extensions()
    )
    if len(files) != N_AUTHORS:
        raise ValueError(f"Expected {N_AUTHORS} upstream images, found {len(files)}")
    rows = []
    for path in files:
        rel = path.relative_to(images)
        target = weights / rel.parent / (rel.name.split(".")[0] + "_model")
        rows.append(
            (
                path.relative_to(root).as_posix(),
                target.relative_to(root).as_posix(),
                sha(path.read_bytes()),
                sha(target.read_bytes()),
            )
        )
    manifest = root / "pairs.csv"
    with manifest.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "weights", "image_sha256", "weights_sha256"])
        writer.writerows(rows)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true")
    source.add_argument(
        "--upstream",
        type=Path,
        help="Root containing data/merged and check_points/latent_flow_merged_8195",
    )
    source.add_argument(
        "--pairs",
        type=Path,
        help="External CSV of 5826 original image/checkpoint pairs",
    )
    p.add_argument("--train", type=Path, default=Path("data/train.zip"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.upstream:
        a.pairs = upstream_manifest(a.upstream)
    if a.pairs:
        write_pack(
            a.out or Path("data/paired.zip"),
            paired(a.pairs),
            "external-pairs",
            sha(a.pairs.read_bytes()),
        )
    elif a.sample:
        write_pack(
            a.out or Path("data/sample528.zip"), div2k(a.train), "DIV2K-sample", TRAIN
        )
    else:
        write_pack(a.out or Path("data/div2k528.zip"), div2k(a.train), "DIV2K", TRAIN)


if __name__ == "__main__":
    main()
