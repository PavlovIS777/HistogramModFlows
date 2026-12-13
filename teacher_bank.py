"""Build a shared, immutable bank of teacher pairs, one file per image."""

import argparse
import hashlib
import json
import time
from pathlib import Path
import zipfile

import torch
from encoders import velocity, hist
from rf_core import load_images
from train_teachers import atomic


@torch.no_grad()
def solve(theta, x, steps):
    z = x
    for i in range(steps):
        z = z + velocity(theta, z, torch.full_like(z[..., :1], i / steps)) / steps
    return z


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_teacher(path, number):
    item = torch.load(path, map_location="cpu", weights_only=True)
    if (
        item["metrics"]["image_id"] != number
        or item["theta"].shape != (8195,)
        or not torch.isfinite(item["theta"]).all()
    ):
        raise ValueError(f"Invalid teacher: {path}")
    return item


def build(a):
    spec = json.loads((a.teachers / "config.json").read_text())
    if spec["first"] != 1 or a.count > spec["count"]:
        raise ValueError("Expected teacher IDs starting at 0001")
    with zipfile.ZipFile(a.archive) as z:
        entries = [(p.filename, p.CRC, p.file_size) for p in z.infolist()]
        if hashlib.sha256(repr(entries).encode()).hexdigest() != spec["zip_id"]:
            raise ValueError("Archive differs from the teacher training set")
        missing = [
            i
            for i in range(1, a.count + 1)
            if not (a.teachers / f"{i:04d}.pt").exists()
        ]
        if missing and not a.follow:
            raise ValueError(
                f"{len(missing)} teachers still missing, first {missing[0]:04d}"
            )
        a.out.mkdir(parents=True, exist_ok=True)
        config = dict(
            teacher=spec,
            count=a.count,
            samples=a.samples,
            steps=a.steps,
            seed=a.seed,
            format=1,
        )
        cfg = a.out / "config.json"
        if cfg.exists() and json.loads(cfg.read_text()) != config:
            raise ValueError("Cache settings changed. Use a separate --out.")
        atomic(cfg, config)
        digests = []
        for i in range(1, a.count + 1):
            name = f"{i:04d}.pt"
            src = a.teachers / name
            dest = a.out / name
            start = time.monotonic()
            while not src.exists():
                if time.monotonic() - start > a.timeout:
                    raise TimeoutError(
                        f"No new teacher for {a.timeout} s. Check teacher log and rerun."
                    )
                time.sleep(3)
            digest = fingerprint(src)
            if dest.exists():
                item = torch.load(dest, map_location="cpu", weights_only=True)
                if item["teacher_sha256"] != digest:
                    raise ValueError(f"Teacher changed: {src}. Select a fresh cache.")
            else:
                teacher = read_teacher(src, i)
                rgb = load_images(z, [i], "cpu").view(1, 528, 528, 3)
                for bins, h in teacher["hist"].items():
                    torch.testing.assert_close(hist(rgb, bins)[0], h)
                rng = torch.Generator().manual_seed(a.seed + i)
                idx = torch.randperm(528 * 528, generator=rng)[: a.samples]
                x = rgb.view(-1, 3)[idx]
                theta = teacher["theta"].to(a.device)[None]
                y = torch.cat(
                    [
                        solve(theta, q[None].to(a.device), a.steps)[0].cpu()
                        for q in x.split(4096)
                    ]
                )
                if not torch.isfinite(y).all():
                    raise FloatingPointError(f"Invalid trajectory for {i}")
                atomic(
                    dest,
                    dict(
                        id=i,
                        teacher_sha256=digest,
                        theta=teacher["theta"],
                        rgb=rgb[0].mul(255).round().byte(),
                        hist=teacher["hist"],
                        x=x,
                        z=y,
                    ),
                )
            digests.append(fingerprint(dest))
            atomic(
                a.out / "status.json",
                dict(cached=i, count=a.count, stage="building", timestamp=time.time()),
            )
            if i % 20 == 0 or i == a.count:
                print(f"Cached {i}/{a.count}", flush=True)
        atomic(a.out / "manifest.json", dict(config=config, files=digests))
        atomic(
            a.out / "status.json",
            dict(
                cached=a.count, count=a.count, stage="complete", timestamp=time.time()
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teachers", type=Path, default=Path("results/reflow"))
    p.add_argument("--archive", type=Path, default=Path("data/train.zip"))
    p.add_argument("--out", type=Path, default=Path("results/bank"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--count", type=int, default=800)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--samples", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--follow", action="store_true", help="Wait for the running teacher trainer"
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Maximum wait per missing file in seconds",
    )
    a = p.parse_args()
    if min(a.count, a.steps, a.samples) < 1 or a.samples > 528 * 528:
        p.error("Check count, sample size and Euler steps")
    if a.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    build(a)
