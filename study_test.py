"""Evaluate clean transfers and changes under pixel permutations on identical pairs."""

import csv
import json
import zipfile
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
import torch

from encoders import load_encoder, velocity
from permutation import image, encode_input, shuffle
from evaluate_encoders import options, evaluate, ring
from teacher_bank import fingerprint
from train_teachers import atomic

LABELS = {
    "official": "ModFlows B6",
    "resize": "3D CNN / resize",
    "sample": "3D CNN / sample",
}
MODES = ["content", "style", "both"]


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def solve(w, x, reverse=False):
    for k in range(8):
        t = torch.full_like(x[..., :1], 1 - k / 8 if reverse else k / 8)
        x = x + (-1 if reverse else 1) * velocity(w, x, t) / 8
    return x


@torch.inference_mode()
def permute(model, pairs, smoke, sampled):
    # Shuffle AFTER input preparation. For every comparison, use the same unshuffled source pixels.
    rows = []
    with zipfile.ZipFile("data/valid.zip") as z:
        from pack_rf import sample_pixels

        images, probes = {}, {}
        for i in sorted(set(sum(pairs, ()))):
            im = image(z, i)
            rgb = np.asarray(im).reshape(-1, 3)
            rng = np.random.default_rng([42, i, 99])
            probes[i] = (
                rgb[rng.choice(len(rgb), 4096, replace=False)].astype(np.float32) / 255
            )
            images[i] = (
                sample_pixels(im, i).astype(np.float32) / 255
                if sampled
                else encode_input(im)
            )
    for rep in range(1 if smoke else 3):
        weights = {}
        for i, rgb in images.items():
            rng = np.random.default_rng([42, i, rep])
            order = rng.permutation(len(rgb))
            ws = []
            for p in [0, 1] if smoke else np.linspace(0, 1, 11):
                perturbed = shuffle(rgb, order, p, rng)
                ws.append(
                    model(torch.from_numpy(perturbed).view(1, 528, 528, 3).cuda())
                )
            weights[i] = torch.cat(ws)
        for src, dst in pairs:
            a, b = weights[src], weights[dst]
            n = len(a)
            x = torch.from_numpy(probes[src]).cuda()
            x = x[None].expand(n, -1, -1)
            t = torch.linspace(0, 1, x.size(1), device="cuda")[None, :, None].expand(
                n, -1, -1
            )
            fields = velocity(a, x, t)
            field_delta = (fields - fields[:1]).square().mean((1, 2)).sqrt().tolist()
            latent = solve(a, x)
            for mode in MODES:
                v = b if mode != "content" else b[:1].expand_as(b)
                u = latent if mode != "style" else latent[:1].expand_as(latent)
                y = solve(v, u, True)
                if not torch.isfinite(y).all():
                    raise FloatingPointError(f"Bad transfer {src} -> {dst}")
                diff = (y.clip(0, 1) - y[:1].clip(0, 1)) * 255
                rmse = diff.square().mean((1, 2)).sqrt().tolist()
                maximum = diff.abs().amax((1, 2)).tolist()
                for k in range(n):
                    rows.append(
                        dict(
                            content=src,
                            style=dst,
                            repeat=rep,
                            mode=mode,
                            fraction=k / (n - 1),
                            rmse255=rmse[k],
                            max_abs255=maximum[k],
                            content_field_rmse=field_delta[k]
                            if mode != "style"
                            else 0.0,
                        )
                    )
    return rows


def figures(out, curves, pairs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, mode in zip(axes, MODES):
        for name, label in LABELS.items():
            rows = [r for r in curves if r["model"] == name and r["mode"] == mode]
            ax.plot(
                [100 * r["fraction"] for r in rows],
                [r["mean_rmse255"] for r in rows],
                marker={"official": "o", "sample": "x", "resize": "s"}[name],
                mfc="none",
                label=label,
            )
        ax.set(title=mode.title(), xlabel="Pixels selected for shuffle (%)")
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Change in transferred RGB (RMSE, 0–255)")
    axes[0].legend()
    fig.savefig(out / "sensitivity.png", dpi=150)
    plt.close(fig)
    grid = Image.new("RGB", (1280, 32 + 256 * len(pairs)), "#152237")
    d = ImageDraw.Draw(grid)
    for k, label in enumerate(["Content", "Style", *LABELS.values()]):
        d.text((128 + k * 256, 16), label, fill="white", anchor="mm", font_size=16)
    for j, (a, b) in enumerate(pairs):
        for k, name in enumerate(LABELS):
            with Image.open(out / name / f"{a:04d}_{b:04d}.png") as strip:
                if not k:
                    grid.paste(strip, (0, 32 + j * 256))
                else:
                    grid.paste(
                        strip.crop((512, 0, 768, 256)), ((2 + k) * 256, 32 + j * 256)
                    )
    grid.save(out / "transfers.png")


def compare(root, smoke=False):
    split = "dev" if smoke else "test"
    count = 2 if smoke else 30
    pairs = ring(split, count)
    paths = {"official": Path("data/b6.pt")}
    for branch in ("sample", "resize"):
        ck = root / branch / "best.pt"
        if (
            fingerprint(ck)
            != json.loads((root / branch / "final.json").read_text())["winner"][
                "sha256"
            ]
        ):
            raise ValueError(f"Stale {branch} model")
        paths[branch] = ck
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    quality = []
    curves = []
    reference = None
    for name in LABELS:
        path = paths[name]
        model = load_encoder(path, "cuda")
        args = options(
            [
                str(path),
                "--split",
                split,
                "--pairs",
                str(count),
                "--out",
                str(out / name),
            ]
        )
        args.original = True
        args.sample_input = name == "sample"
        metrics = evaluate(model, args)
        with (out / name / "pairs.csv").open() as f:
            paired = list(csv.DictReader(f))
        keys = [(r["content"], r["style"], r["input_sw1"]) for r in paired]
        if reference is None:
            reference = keys
        if reference != keys:
            raise RuntimeError("Pair sampling mismatch")
        raw = permute(model, pairs, smoke, args.sample_input)
        table(out / name / "permutations.csv", raw)
        for mode in MODES:
            for p in sorted({r["fraction"] for r in raw}):
                subset = [r for r in raw if r["mode"] == mode and r["fraction"] == p]
                curves.append(
                    dict(
                        model=name,
                        mode=mode,
                        fraction=p,
                        mean_rmse255=float(np.mean([r["rmse255"] for r in subset])),
                        max_abs255=max(r["max_abs255"] for r in subset),
                    )
                )
        quality.append(
            dict(
                model=name,
                **metrics,
                parameters=sum(p.numel() for p in model.parameters()),
                max_shuffle_change255=max(r["max_abs255"] for r in raw),
                max_field_rmse=max(r["content_field_rmse"] for r in raw),
            )
        )
        print(quality[-1], flush=True)
    table(out / "summary.csv", quality)
    table(out / "sensitivity.csv", curves)
    figures(out, curves, pairs[:4])
    atomic(
        out / "run.json",
        dict(split=split, models={k: fingerprint(v) for k, v in paths.items()}),
    )
