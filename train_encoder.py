"""Distill the same teacher queries into B6 and RGB histogram encoders."""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from encoders import build_encoder, velocity
from teacher_bank import fingerprint
from train_teachers import atomic


def load_bank(folder, kind):
    manifest = folder / "manifest.json"
    if not manifest.exists():
        raise ValueError("Run teacher_bank.py to completion first")
    info = json.loads(manifest.read_text())
    if len(info["files"]) != info["config"]["count"]:
        raise ValueError("Incomplete bank")
    bank = {}
    for i, sha in enumerate(info["files"], 1):
        p = folder / f"{i:04d}.pt"
        if fingerprint(p) != sha:
            raise ValueError(f"Corrupt bank item {i}")
        item = torch.load(p, map_location="cpu", weights_only=True)
        if item["id"] != i:
            raise ValueError("Bank index mismatch")
        item["features"] = item["rgb"] if kind == "b6" else item["hist"][int(kind[4:])]
        for key in ("x", "z", "theta", "features"):
            v = item[key]
            if key not in bank:
                bank[key] = v.new_empty((len(info["files"]), *v.shape))
            bank[key][i - 1].copy_(v)
    return bank


def queries(bank, batch, pixels, seed, device):
    # Draw independently of dropout, initialization and all global PRNG states.
    source = bank["x"].device
    g = torch.Generator(device=source).manual_seed(seed)
    n, m, _ = bank["x"].shape
    ids = torch.randperm(n, generator=g, device=source)[:batch]
    idx = torch.randint(m, (batch, pixels), generator=g, device=source)
    x, z = [bank[key][ids[:, None], idx].to(device) for key in ("x", "z")]
    t = torch.rand(batch, pixels, 1, generator=g, device=source).to(device)
    q = torch.lerp(x, z, t)
    with torch.no_grad():
        target = velocity(bank["theta"][ids].to(device), q, t)
    transforms = torch.randint(8, (batch,), generator=g, device=source)
    return ids, transforms, q, t, target


def features(bank, ids, transforms, kind, device):
    data = bank["features"][ids].to(device)
    if kind != "b6":
        return data
    # D4 transforms leave the histogram and the empirical distribution unchanged.
    frames = [
        torch.rot90(im.flip(1) if r >= 4 else im, r % 4, (0, 1))
        for im, r in zip(data, transforms.tolist())
    ]
    return torch.stack(frames).float() / 255


def fit(a, dataset=None):
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if not cuda:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if a.bf16 and (not cuda or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 requires a compatible CUDA GPU")
    torch.manual_seed(a.seed)
    if dataset is None:
        bank = load_bank(a.bank, a.kind)
        digest = fingerprint(a.bank / "manifest.json")
    else:
        bank, digest = dataset
    if not 1 <= a.batch <= len(bank["x"]):
        raise ValueError("Batch must fit the number of images in the bank")
    net = build_encoder(a.kind).to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    config = dict(
        kind=a.kind,
        bank_sha256=digest,
        seed=a.seed,
        batch=a.batch,
        pixels=a.pixels,
        lr=a.lr,
        bf16=a.bf16,
        micro=a.micro,
        device=a.device,
        torch=str(torch.__version__),
    )
    if dataset is not None:
        config["sampling_device"] = str(bank["x"].device)
    a.out.mkdir(exist_ok=True, parents=True)
    file = a.out / "last.ckpt"
    start = 0
    if file.exists():
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume settings differ. Choose a new --out")
        start = saved["step"]
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["rng"])
        if cuda:
            torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved
    elif any(p.name != "last.ckpt.tmp" for p in a.out.iterdir()):
        raise ValueError("New run requires an empty --out")
    else:
        atomic(
            file,
            dict(
                kind=a.kind,
                step=0,
                model=net.state_dict(),
                config=config,
                opt=opt.state_dict(),
                rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state() if cuda else None,
            ),
        )
    history = a.out / "history.jsonl"
    if history.exists() and start < a.steps:
        valid = []
        for line in history.read_text().splitlines():
            try:
                if json.loads(line)["step"] <= start:
                    valid.append(line + "\n")
            except json.JSONDecodeError:
                break
        history.write_text("".join(valid), encoding="utf8")
    if start > a.steps:
        raise ValueError("Checkpoint already beyond requested steps")
    print(
        a.kind,
        "parameters",
        sum(p.numel() for p in net.parameters()),
        "resuming from",
        start,
        flush=True,
    )
    begin = time.monotonic()
    accumulator = torch.zeros((), device=device)
    since = start
    for step in range(start + 1, a.steps + 1):
        ids, transforms, q, t, y = queries(
            bank, a.batch, a.pixels, a.seed + step, device
        )
        opt.zero_grad(set_to_none=True)
        for offset in range(0, a.batch, a.micro):
            sl = slice(offset, offset + a.micro)
            h = features(
                bank,
                ids[sl],
                transforms[sl],
                a.kind,
                device,
            )
            with torch.autocast(
                device_type=device.type, enabled=a.bf16, dtype=torch.bfloat16
            ):
                theta = net(h) if a.kind == "b6" else net.predict_hist(h)
            pred = velocity(theta.float(), q[sl], t[sl])
            loss = (pred - y[sl]).square().sum() / y.numel()
            loss.backward()
            accumulator += loss.detach()
        opt.step()
        if step == 1 and not all(torch.isfinite(p).all() for p in net.parameters()):
            raise FloatingPointError("Nonfinite parameter after first update")
        save = step % a.every == 0 or step == a.steps
        if save or step % a.log_every == 0:
            mse = accumulator.item() / (step - since)
            if not math.isfinite(mse):
                raise FloatingPointError(f"Nonfinite MSE at step {step}")
            since = step
            accumulator.zero_()
            elapsed = time.monotonic() - begin
            status = dict(
                step=step,
                steps=a.steps,
                velocity_mse=mse,
                session_seconds=round(elapsed, 2),
                eta_seconds=int(elapsed * (a.steps - step) / (step - start)),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1)
                if cuda
                else None,
            )
            print(json.dumps(status), flush=True)
            atomic(a.out / "status.json", status)
            with (a.out / "history.jsonl").open("a", encoding="utf8") as log:
                print(json.dumps(status), file=log)
        if save:
            model = dict(kind=a.kind, step=step, model=net.state_dict(), config=config)
            atomic(
                file,
                dict(
                    **model,
                    opt=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state() if cuda else None,
                ),
            )
    # Regenerate the inference artifact even after interruption immediately after last.ckpt.
    atomic(
        a.out / "encoder.pt",
        dict(kind=a.kind, step=a.steps, model=net.state_dict(), config=config),
    )


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["b6", "hist8", "hist16", "hist32", "conv16"])
    p.add_argument("--bank", type=Path, default=Path("results/bank"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bf16", action="store_true")
    for key, v in dict(
        batch=8, micro=2, pixels=1024, steps=10000, seed=42, every=1000, log_every=50
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=v)
    a = p.parse_args(argv)
    if (
        min(a.batch, a.micro, a.pixels, a.steps, a.every, a.log_every, a.lr) <= 0
        or a.batch % a.micro
    ):
        p.error("Positive hyperparameters required and micro must divide batch")
    a.out = a.out or Path("results/encoders") / a.kind
    return a


if __name__ == "__main__":
    fit(arguments())
