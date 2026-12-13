"""Train individual RFs or import paired checkpoints, then distill a histogram CNN."""

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import torch
from pack_rf import N_AUTHORS, sha
from prepare import TRAIN
from rf_core import load_images
from teacher_bank import fingerprint
from train_teachers import atomic, histograms
from vendor.modflows.neural_ode import NeuralODE, uniform_latent


def flatten(net):
    return torch.cat(
        [
            p.detach().cpu().flatten()
            for p in (
                net.layer_1.weight,
                net.layer_1.bias,
                net.layer_2.weight,
                net.layer_2.bias,
            )
        ]
    )


def decode(raw):
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    net = NeuralODE(3, "cpu", hidden=1024)
    if not all(
        v.dtype == torch.float32 and torch.isfinite(v).all() for v in state.values()
    ):
        raise ValueError("Expected finite float32 RF checkpoint")
    net.load_state_dict(state, strict=True)
    return net


def update(net, opt, x, z, k, paired):
    # Same coupling as train_ode, using permutations on the training device.
    j = torch.randperm(len(x), device=x.device)[:k]
    i = j if paired else torch.randperm(len(x), device=x.device)[:k]
    a, b = x[i], z[j]
    t = torch.rand(k, 1, device=x.device)
    opt.zero_grad(set_to_none=True)
    loss = ((b - a) - net(t * b + (1 - t) * a, t)).square().mean()
    loss.backward()
    opt.step()
    return loss.detach()


def fit_one(x, number, folder, cfg):
    cuda = x.is_cuda
    torch.manual_seed(cfg["seed"] + number - 1)
    net = NeuralODE(3, x.device, hidden=1024)

    def optimizer():
        return torch.optim.Adam(net.parameters(), lr=5e-4)

    opt = optimizer()
    z = uniform_latent(3, len(x)).to(x.device)
    path = folder / f"active_{number:04d}.ckpt"
    start = 0
    steps = cfg["steps"]
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["config"] != cfg or ck["number"] != number:
            raise ValueError("Mismatched RF checkpoint")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        z = ck["z"].to(x.device)
        torch.set_rng_state(ck["rng"])
        if cuda:
            torch.cuda.set_rng_state(ck["cuda_rng"])
    begin = time.monotonic()
    for s in range(start, 2 * steps):
        if s == steps:
            # At the boundary the saved net is still the first RF.
            z = torch.cat([net.sample(chunk, N=100) for chunk in x.split(32768)])
            if not torch.isfinite(z).all():
                raise FloatingPointError("Invalid Reflow pairs")
            opt = optimizer()
        loss = update(net, opt, x, z, cfg["batch"], s >= steps)
        n = s + 1
        if n % 1000 == 0 or n in (steps, 2 * steps):
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Image {number} step {n}")
            atomic(
                path,
                dict(
                    number=number,
                    config=cfg,
                    step=n,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    z=z,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if cuda else None,
                ),
            )
            dt = time.monotonic() - begin
            status = dict(
                image=number,
                step=n,
                total=2 * steps,
                loss=loss.item(),
                phase="rf" if n <= steps else "reflow",
                updates_s=(n - start) / dt,
            )
            atomic(folder / "status.json", status)
            print(json.dumps(status), flush=True)
    return net


def verify_pack(z, mode):
    index = json.loads(z.read("index.json"))
    original = mode == "paired"
    rows = index["rows"]
    if original:
        if index["source"] != "external-pairs" or len(rows) != N_AUTHORS:
            raise ValueError("Paired mode requires the external image/weight pack")
    elif (
        index["source"] not in ("DIV2K", "DIV2K-sample")
        or index["source_sha256"] != TRAIN
        or len(rows) != 800
    ):
        raise ValueError("Reproduction needs a verified DIV2K pack")
    for i, r in enumerate(rows, 1):
        rgb = z.read(f"rgb/{i:04d}.bin")
        if r["id"] != i or len(rgb) != 528**2 * 3 or sha(rgb) != r["rgb_sha256"]:
            raise ValueError(f"Bad RGB input {i}")
        if original and sha(z.read(f"weights/{i:04d}.pt")) != r["weights_sha256"]:
            raise ValueError(f"Bad checkpoint {i}")
    return rows


def teachers(args, folder):
    with zipfile.ZipFile(args.archive) as z:
        rows = verify_pack(z, args.mode)
        full = len(rows)
        count = 2 if args.smoke else (full if args.count is None else args.count)
        if not 1 <= count <= full or (args.mode == "paired" and count != full):
            raise ValueError("Invalid count for this source")
        entries = [(p.filename, p.CRC, p.file_size) for p in z.infolist()]
        cfg = dict(
            first=1,
            count=count,
            source=args.mode,
            zip_id=sha(repr(entries).encode()),
            index_sha256=sha(z.read("index.json")),
            width=1024,
            format=1,
        )
        if args.mode == "reproduce":
            cfg.update(
                batch=51200,
                steps=(8 if getattr(args, "fast", False) else 2)
                if args.smoke
                else 50000,
                seed=42,
                torch=str(torch.__version__),
                device=args.device,
                lr=5e-4,
                reflow_euler=100,
            )
            if getattr(args, "fast", False):
                cfg.update(
                    group=args.group,
                    batch=args.batch,
                    graph=not args.eager and args.device == "cuda",
                    bf16=args.bf16,
                    format=2,
                )
        folder.mkdir(parents=True, exist_ok=True)
        spec = folder / "config.json"
        if spec.exists():
            if json.loads(spec.read_text()) != cfg:
                raise ValueError("Different run parameters. Use a new --out.")
        elif any(folder.iterdir()):
            raise ValueError("Unrecognized output directory")
        else:
            atomic(spec, cfg)
        exports = folder / "state_dict"
        exports.mkdir(exist_ok=True)
        if "group" in cfg:
            from fast_rf import train_groups

            train_groups(z, rows, folder, cfg)
        hashes = []
        for i, row in enumerate(rows[:count], 1):
            path = folder / f"{i:04d}.pt"
            state = exports / path.name
            active = folder / f"active_{i:04d}.ckpt"
            if path.exists():
                item = torch.load(path, map_location="cpu", weights_only=True)
                if (
                    item["record"] != row
                    or item["metrics"]["image_id"] != i
                    or fingerprint(state) != item["state_sha256"]
                    or (
                        args.mode == "paired"
                        and row["weights_sha256"] != item["state_sha256"]
                    )
                ):
                    raise ValueError(f"Bad saved model {i}")
                torch.testing.assert_close(
                    flatten(decode(state.read_bytes())), item["theta"], atol=0, rtol=0
                )
            else:
                x = load_images(z, [i], args.device)[0]
                if args.mode == "paired":
                    raw = z.read(f"weights/{i:04d}.pt")
                    net = decode(raw)
                    tmp = state.with_suffix(".tmp")
                    tmp.write_bytes(raw)
                    tmp.replace(state)
                else:
                    net = fit_one(x, i, folder, cfg)
                    atomic(state, {k: v.cpu() for k, v in net.state_dict().items()})
                theta = flatten(net)
                if not torch.isfinite(theta).all():
                    raise FloatingPointError(f"Bad teacher {i}")
                atomic(
                    path,
                    dict(
                        metrics=dict(image_id=i),
                        theta=theta,
                        hist=histograms(x.cpu()),
                        state_sha256=fingerprint(state),
                        record=row,
                    ),
                )
            hashes.append(fingerprint(path))
            active.unlink(missing_ok=True)
            atomic(
                folder / "status.json", dict(completed=i, count=count, phase="exported")
            )
            if i % 50 == 0 or i == count:
                print(f"Verified {i}/{count} RFs", flush=True)
        atomic(folder / "manifest.json", dict(config=cfg, files=hashes))
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["paired", "reproduce"])
    p.add_argument("--archive", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--count", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--until", choices=["rf", "bank", "cnn", "eval"], default="cnn")
    p.add_argument("--cnn-steps", type=int, default=10000)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--batch", type=int, default=51200)
    p.add_argument("--group", type=int, default=2)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()
    if not (1 <= args.batch <= 528**2 and args.group > 0):
        p.error("Invalid RF batch or group size")
    if args.fast and args.mode != "reproduce":
        p.error("Fast training applies only to reproduce")
    if not args.fast and (
        args.bf16 or args.eager or args.batch != 51200 or args.group != 2
    ):
        p.error("RF optimizations require --fast")
    if args.smoke and (args.mode != "reproduce" or args.count is not None):
        p.error("Smoke is a separate two-image reproduction")
    if args.cnn_steps < 1:
        p.error("Positive CNN step count required")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            p.error("CUDA is unavailable. Check PyTorch and the NVIDIA driver.")
        print(torch.cuda.get_device_name(), flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    args.archive = args.archive or Path("data") / (
        "paired.zip" if args.mode == "paired" else "div2k528.zip"
    )
    root = args.out or Path("results/a100") / ("smoke" if args.smoke else args.mode)
    if args.fast and args.out is None:
        root = root.with_name(root.name + "_fast")
    rf, bank, cnn = root / "rf", root / "bank", root / "conv16"
    count = teachers(args, rf)
    if args.until == "rf":
        return

    def run(script, *params):
        subprocess.run(
            [sys.executable, script, *map(str, params), "--device", args.device],
            check=True,
        )

    run(
        "teacher_bank.py",
        "--archive",
        args.archive,
        "--teachers",
        rf,
        "--count",
        count,
        "--out",
        bank,
    )
    if args.until == "bank":
        return
    batch = min(count, 8)
    run(
        "train_encoder.py",
        "conv16",
        "--bank",
        bank,
        "--out",
        cnn,
        "--steps",
        2 if args.smoke else args.cnn_steps,
        "--batch",
        batch,
        "--micro",
        batch,
        "--pixels",
        1024,
        "--lr",
        0.0001,
        "--every",
        500,
    )
    if args.until == "eval":
        for tag, path in [
            ("conv16", cnn / "encoder.pt"),
            ("official_b6", "data/b6.pt"),
        ]:
            run(
                "evaluate_encoders.py",
                path,
                "--split",
                "dev",
                "--out",
                root / tag / "dev",
            )


if __name__ == "__main__":
    main()
