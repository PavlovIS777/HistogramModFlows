"""Evaluate one encoder on fixed DIV2K validation pairs, without fitting any RF."""

import argparse
import csv
import json
from pathlib import Path
import zipfile
import time

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
import torch

from permutation import encode_input, image, sw1
from vendor.modflows.neural_ode import NeuralODE


SPLITS = {"dev": (801, 50), "test": (871, 30)}


def ring(split, count):
    start, size = SPLITS[split]
    if not 1 <= count <= size:
        raise ValueError(f"Use 1 to {size} pairs for {split}")
    return [(start + i, start + (i + 1) % size) for i in range(count)]


def equalized_gray(rgb):
    gray = Image.fromarray(np.rint(rgb.clip(0, 1) * 255).astype(np.uint8)).convert("L")
    return np.asarray(ImageOps.equalize(gray), dtype=np.float64) / 255


def gray_ssim(source, result):
    """SSIM on separately equalized 8-bit luminance, 11x11 Gaussian window."""
    x, y = map(equalized_gray, (source, result))

    def avg(a):
        return gaussian_filter(a, sigma=1.5, truncate=3.5)[5:-5, 5:-5]

    mx, my = avg(x), avg(y)
    var_x, var_y, cov = avg(x * x) - mx * mx, avg(y * y) - my * my, avg(x * y) - mx * my
    luminance = (2 * mx * my + 0.01**2) / (mx * mx + my * my + 0.01**2)
    contrast = (2 * cov + 0.03**2) / (var_x + var_y + 0.03**2)
    return float((luminance * contrast).mean())


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument(
        "--pairs", type=int, help="Prefix length, defaults to the whole split"
    )
    p.add_argument("--examples", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--size", type=int, default=256, help="Square preview and SSIM resolution"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--archive", type=Path, default=Path("data/valid.zip"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--original",
        action="store_true",
        help="Measure both palettes using original image pixels",
    )
    p.add_argument(
        "--sample-input",
        action="store_true",
        help="Feed fixed sampled RGB values to histogram encoder",
    )
    args = p.parse_args(argv)
    size = SPLITS[args.split][1]
    if args.pairs is None:
        args.pairs = size
    if (
        not 1 <= args.pairs <= size
        or min(args.steps, args.size - 10, args.examples + 1) < 1
    ):
        p.error(f"Use 1..{size} pairs, steps >= 1, size >= 11 and examples >= 0")
    if args.out is None:
        args.out = args.checkpoint.parent / f"eval_{args.checkpoint.stem}_{args.split}"
    return args


@torch.inference_mode()
def evaluate(model, args):
    model.eval()
    a, b = [NeuralODE(3, args.device, hidden=1024).eval() for _ in range(2)]
    gen = torch.Generator().manual_seed(args.seed)
    dirs = torch.nn.functional.normalize(torch.randn(64, 3, generator=gen), dim=1).T.to(
        args.device
    )
    args.out.mkdir(exist_ok=True, parents=True)
    records = []

    def clock():
        if torch.device(args.device).type == "cuda":
            torch.cuda.synchronize(args.device)
        return time.perf_counter()

    with zipfile.ZipFile(args.archive) as z:

        def encode(number):
            im = image(z, number)
            rgb = torch.from_numpy(encode_input(im)).to(args.device)
            batch = rgb.view(1, 528, 528, 3)
            if args.sample_input:
                from pack_rf import sample_pixels

                batch = (
                    torch.from_numpy(sample_pixels(im, number))
                    .to(args.device)
                    .float()
                    .view(1, 528, 528, 3)
                    / 255
                )
            if number == SPLITS[args.split][0]:
                model(batch)  # one warm-up outside the measured interval
            start = clock()
            theta = model(batch).float().reshape(8195)
            elapsed_ms = 1000 * (clock() - start)
            if not torch.isfinite(theta).all():
                raise ValueError(f"Invalid weights for image {number}")
            small = torch.nn.functional.interpolate(
                rgb.reshape(528, 528, 3).permute(2, 0, 1)[None],
                size=args.size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            if args.original:
                rgb = (
                    torch.from_numpy(np.array(im).reshape(-1, 3))
                    .to(args.device)
                    .float()
                    / 255
                )
            return theta, rgb, small[0].permute(1, 2, 0).contiguous(), elapsed_ms

        def sample(rgb):
            idx = torch.randint(len(rgb), (4096,), generator=gen)
            return rgb[idx.to(args.device)]

        pairs = ring(args.split, args.pairs)
        first = current = encode(pairs[0][0])
        for i, (src, dst) in enumerate(pairs):
            style = first if dst == pairs[0][0] else encode(dst)
            a.set_weights(current[0])
            b.set_weights(style[0])
            x, target = sample(current[1]), sample(style[1])
            cube = torch.rand(x.shape, generator=gen).to(args.device)
            latent = a.sample(x, N=args.steps)
            back = a.inv_sample(latent, N=args.steps)
            y = b.inv_sample(latent, N=args.steps).clip(0, 1)
            start = clock()
            preview = (
                torch.cat(
                    [
                        b.inv_sample(a.sample(chunk, N=args.steps), N=args.steps)
                        for chunk in current[2].view(-1, 3).split(8192)
                    ]
                )
                .view_as(current[2])
                .clip(0, 1)
            )
            transfer_ms = 1000 * (clock() - start)
            if not torch.isfinite(preview).all():
                raise ValueError(f"Invalid preview for pair {src}, {dst}")
            source, reference, output = (
                t.cpu().numpy() for t in (current[2], style[2], preview)
            )
            projections = (target @ dirs).sort(0).values
            row = dict(
                content=src,
                style=dst,
                input_sw1=sw1(x, projections, dirs).item(),
                style_sw1=sw1(y, projections, dirs).item(),
                cube_sw1=sw1(latent, (cube @ dirs).sort(0).values, dirs).item(),
                cycle_rmse=(back - x).square().mean().sqrt().item(),
                gray_ssim=gray_ssim(source, output),
                encoder_ms=current[3],
                transfer_ms=transfer_ms,
                total_ms=current[3] + style[3] + transfer_ms,
            )
            if not np.isfinite(list(row.values())).all():
                raise ValueError(f"Invalid metrics for pair {src}, {dst}")
            if i < args.examples:
                strip = np.concatenate((source, reference, output), axis=1)
                Image.fromarray(np.rint(strip * 255).astype(np.uint8)).save(
                    args.out / f"{src:04d}_{dst:04d}.png"
                )
            records.append(row)
            current = style
    with (args.out / "pairs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    means = {
        k: float(np.mean([r[k] for r in records]))
        for k in records[0]
        if k not in ("content", "style")
    }
    report = dict(
        settings=vars(args),
        mean=means,
        parameters=sum(p.numel() for p in model.parameters()),
        torch=str(torch.__version__),
        samples=4096,
        directions=64,
    )
    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf8"
    )
    return means


if __name__ == "__main__":
    args = options()
    from encoders import load_encoder

    print(
        json.dumps(evaluate(load_encoder(args.checkpoint, args.device), args), indent=2)
    )
