"""Paired teacher evaluation and optional reconstruction of the Resize loss trace."""

import argparse
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

import fast_rf
from encoders import load_encoder
from evaluate_encoders import gray_ssim
from pack_rf import sha
from rf_core import load_images
from study import PACKS, check_inputs, read
from study_test import solve, table
from teacher_bank import fingerprint, read_teacher
from train_teachers import atomic

KEYS = ("cube_sw1", "cycle_rmse", "outside", "as_content", "as_style")
NAMES = {"resize": "Resize RF", "sample": "Sample RF", "b6": "ModFlows B6"}


def weights(root, mode, n):
    folder = root / mode / "teachers" / "rf"
    if not (folder / "manifest.json").exists():
        raise FileNotFoundError(
            f"{folder} is incomplete. Wait for export or use --resize-only."
        )
    manifest = read(folder / "manifest.json")
    cfg = manifest["config"]
    with zipfile.ZipFile(PACKS[mode]) as z:
        index = z.read("index.json")
    if (
        cfg["count"] != n
        or len(manifest["files"]) != n
        or cfg["index_sha256"] != sha(index)
        or cfg != read(folder / "config.json")
    ):
        raise ValueError(f"Wrong training pack for {folder}")
    rows = json.loads(index)["rows"]
    result = []
    for i, digest in enumerate(manifest["files"], 1):
        p = folder / f"{i:04d}.pt"
        if fingerprint(p) != digest:
            raise ValueError(f"Changed teacher {p}")
        item = read_teacher(p, i)
        if item["record"] != rows[i - 1]:
            raise ValueError(f"Teacher/image mismatch {p}")
        result.append(item["theta"])
    return torch.stack(result), cfg


def replay(root, out, n):
    ref, cfg = weights(root, "resize", n)
    first = 129 if n == 800 else 1
    if cfg["group"] != 64 or cfg["steps"] != (50000 if n == 800 else 8):
        raise ValueError("Expected the matched study configuration")
    ids = list(range(first, min(first + 64, n + 1)))
    trace = []
    stride = 1000 if n == 800 else 1
    steps = cfg["steps"]

    class Recorder(fast_rf.Runner):
        def step(self):
            loss = super().step()
            self.iteration = getattr(self, "iteration", 0) + 1
            if self.iteration % stride == 0:
                trace.append(loss.detach().clone())
            return loss

    # Reuse the training loop in isolation. Never modify production checkpoints.
    from unittest.mock import patch

    with (
        tempfile.TemporaryDirectory(dir=out) as tmp,
        zipfile.ZipFile(PACKS["resize"]) as z,
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(fast_rf, "Runner", Recorder),
    ):
        x = load_images(z, ids, "cuda")
        w = fast_rf.fit(x, ids, Path(tmp), cfg)
        losses = torch.stack(trace)
        means = losses.mean(1).cpu().numpy()
        losses = losses.cpu().numpy()
    delta = (w - ref[first - 1 : first - 1 + len(ids)]).abs().amax(1).numpy()
    exact = bool(np.all(delta == 0))
    logmatch = None
    if n == 800 and Path("data/resize_129_trace.json").exists():
        original = np.asarray(read(Path("data/resize_129_trace.json")))
        logmatch = bool(np.array_equal(original, means))
    stats = dict(
        weights_match=exact,
        logged_means_match=logmatch,
        max_weight_delta=float(delta.max()),
        torch=str(torch.__version__),
        training_torch=cfg["torch"],
        gpu=torch.cuda.get_device_name(),
    )
    atomic(out / "verification.json", stats)
    table(
        out / "trace.csv",
        [
            dict(
                step=(j + 1) * stride,
                mean_loss=float(means[j]),
                **{f"img_{i:04d}": float(row[k]) for k, i in enumerate(ids)},
            )
            for j, row in enumerate(losses)
        ],
    )
    tail = losses[-10:] if n == 800 else losses[-steps:]
    last_phase = losses[len(losses) // 2 :]
    top = last_phase.argmax(1)
    table(
        out / "reflow_peaks.csv",
        [
            dict(
                step=steps + (j + 1) * stride,
                group_mean=float(row.mean()),
                image_id=ids[k],
                highest_loss=float(row[k]),
                share_pct=float(100 * row[k] / row.sum()),
            )
            for j, (row, k) in enumerate(zip(last_phase, top))
        ],
    )
    ranking = [
        dict(
            image_id=i,
            final_loss=float(tail[-1, k]),
            last10_mean=float(tail[:, k].mean()),
            peak_count=int((top == k).sum()),
            reflow_max=float(last_phase[:, k].max()),
            final_share_pct=float(100 * tail[-1, k] / tail[-1].sum()),
            weight_delta=float(delta[k]),
        )
        for k, i in enumerate(ids)
    ]
    ranking.sort(key=lambda r: -r["final_loss"])
    table(out / "loss_rank.csv", ranking)
    print(stats, flush=True)
    print(
        "Matched replay"
        if exact and logmatch
        else "Replay only. Original cause unconfirmed.",
        ranking[:5],
    )
    gallery(out / "loss_rank.jpg", ranking, "final_loss")


def gallery(path, rows, key):
    canvas = Image.new("RGB", (4 * 192, 3 * 177), "#172334")
    draw = ImageDraw.Draw(canvas)
    with zipfile.ZipFile(PACKS["resize"]) as z:
        for j, r in enumerate(rows[:12]):
            i = r["image_id"]
            im = Image.frombytes("RGB", (528, 528), z.read(f"rgb/{i:04d}.bin")).resize(
                (188, 145)
            )
            x, y = j % 4 * 192, j // 4 * 177
            canvas.paste(im, (x, y))
            draw.text((x + 4, y + 149), f"{i:04d}  {key} {r[key]:.5g}", font_size=12)
    canvas.save(path, quality=92)


def sw(a, b, d):
    return ((a @ d).sort(1).values - (b @ d).sort(1).values).abs().mean((1, 2))


@torch.inference_mode()
def evaluate(root, out, n, resize_only):
    check_inputs()
    modes = ["resize"] if resize_only else ["resize", "sample", "b6"]
    models = {}
    cfgs = {}
    for mode in modes:
        if mode != "b6":
            models[mode], cfgs[mode] = weights(root, mode, n)
    if "sample" in cfgs:
        for key in ["batch", "bf16", "steps", "seed", "group", "lr", "width"]:
            if cfgs["resize"][key] != cfgs["sample"][key]:
                raise ValueError(f"Mismatch in {key}")
    with (
        zipfile.ZipFile(PACKS["resize"]) as z,
        np.load("data/native_probes.npz") as data,
    ):
        rows = json.loads(z.read("index.json"))["rows"]
        if list(data["hashes"]) != [r["image_sha256"] for r in rows]:
            raise ValueError("Native probes do not match these images")
        rgb = torch.from_numpy(data["rgb"][:n]).cuda().float() / 255
        x, target = rgb.split(4096, 1)
        if "b6" in modes:
            net = load_encoder("data/b6.pt", "cuda")
            ws = []
            for start in range(0, n, 8):
                images = load_images(z, range(start + 1, min(n, start + 8) + 1), "cuda")
                ws.append(net(images.view(-1, 528, 528, 3)).cpu())
            models["b6"] = torch.cat(ws)
            del net
    g = torch.Generator().manual_seed(134)
    dirs = F.normalize(torch.randn(64, 3, generator=g), dim=1).T.cuda()
    cube = torch.rand(x.shape, generator=g).cuda()
    offsets = [1, 137, 311] if n == 800 else [1]
    ids = torch.arange(n, device="cuda")
    clean = (
        torch.stack([sw(x, target.roll(-k, 0), dirs) for k in offsets], 1).cpu().numpy()
    )
    report = []
    pairs = []
    for mode, w in models.items():
        w = w.cuda()
        base = []
        styles = []
        ssims = []
        with zipfile.ZipFile(PACKS["resize"]) as z:
            for start in range(0, n, 8):
                sl = ids[start : start + 8]
                a = w[sl]
                z0 = solve(a, x[sl])
                back = solve(a, z0, True)
                base.append(
                    torch.stack(
                        [
                            sw(z0, cube[sl], dirs),
                            (back - x[sl]).square().mean((1, 2)).sqrt(),
                            ((z0 < 0) | (z0 > 1)).any(2).float().mean(1),
                        ],
                        1,
                    )
                )
                losses = []
                for off in offsets:
                    dst = (sl + off) % n
                    y = solve(w[dst], z0, True)
                    if not torch.isfinite(y).all():
                        raise ValueError("Invalid inverse")
                    losses.append(sw(y.clamp(0, 1), target[dst], dirs))
                styles.append(torch.stack(losses, 1))
                # One cyclic pair per image for grayscale structure, common 128-pixel preview.
                raw = load_images(z, range(start + 1, start + len(sl) + 1), "cuda")
                thumb = (
                    F.interpolate(
                        raw.view(-1, 528, 528, 3).permute(0, 3, 1, 2),
                        size=128,
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )
                preview = torch.cat(
                    [
                        solve(w[(sl + 1) % n], solve(a, q), True)
                        for q in thumb.flatten(1, 2).split(4096, 1)
                    ],
                    1,
                )
                if not torch.isfinite(preview).all():
                    raise ValueError("Invalid preview")
                ssims.extend(
                    gray_ssim(u, v)
                    for u, v in zip(
                        thumb.cpu().numpy(),
                        preview.view_as(thumb).clamp(0, 1).cpu().numpy(),
                    )
                )
                if (start + len(sl)) % 100 == 0 or start + len(sl) == n:
                    print(mode, start + len(sl), "/", n, flush=True)
        b = torch.cat(base).cpu().numpy()
        s = torch.cat(styles).cpu().numpy()
        if not np.isfinite(b).all():
            raise ValueError("Invalid latent trajectory")
        incoming = np.stack([np.roll(s[:, j], k) for j, k in enumerate(offsets)], 1)
        values = np.column_stack([b, s.mean(1), incoming.mean(1)])
        # Flag the worst 5% of the entire dataset separately for each diagnostic.
        limits = np.quantile(values, 0.95, axis=0)
        images = []
        for i, v in enumerate(values):
            flags = [key for key, q, t in zip(KEYS, v, limits) if q > t]
            images.append(
                dict(
                    image_id=i + 1,
                    **dict(zip(KEYS, v)),
                    gray_ssim=ssims[i],
                    flags=" ".join(flags),
                    flag_count=len(flags),
                )
            )
            for j, k in enumerate(offsets):
                pairs.append(
                    dict(
                        model=mode,
                        content=i + 1,
                        style=(i + k) % n + 1,
                        input_sw1=clean[i, j],
                        style_sw1=s[i, j],
                        gray_ssim=ssims[i] if j == 0 else "",
                    )
                )
        table(out / f"{mode}_images.csv", images)
        suspect = images[128:192] if n == 800 else images
        suspect.sort(key=lambda r: (-r["flag_count"], -r["cycle_rmse"]))
        table(out / f"{mode}_group.csv", suspect)
        gallery(out / f"{mode}_group.jpg", suspect, "flag_count")
        report.append(
            dict(
                model=mode,
                input_sw1=clean.mean(),
                style_sw1=s.mean(),
                median_sw1=np.median(s),
                cube_sw1=b[:, 0].mean(),
                cycle_rmse=b[:, 1].mean(),
                outside=b[:, 2].mean(),
                gray_ssim=np.mean(ssims),
                improved_pairs=int((s < clean).sum()),
                pairs=s.size,
            )
        )
        print(report[-1], flush=True)
        print(
            "Group screening",
            [(r["image_id"], r["flags"]) for r in suspect[:5]],
            flush=True,
        )
    table(out / "pairs.csv", pairs)
    table(out / "summary.csv", report)
    atomic(
        out / "settings.json",
        dict(
            config=cfgs,
            offsets=offsets,
            probes=fingerprint(Path("data/native_probes.npz")),
            torch=str(torch.__version__),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resize-only", action="store_true")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Retrain group 129-192 in a temporary directory to recover individual losses",
    )
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path("results/palette_smoke" if args.smoke else "results/palette")
    n = 2 if args.smoke else 800
    out = root / (
        "replay" if args.replay else "audit_resize" if args.resize_only else "audit"
    )
    out.mkdir(exist_ok=True, parents=True)
    if args.replay:
        replay(root, out, n)
    else:
        evaluate(root, out, n, args.resize_only)


if __name__ == "__main__":
    main()
