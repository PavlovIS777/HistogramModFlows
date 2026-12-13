"""Paired CUDA timing for the A100 recipe, including a full RGB round trip."""

import argparse
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image
import torch

from a100 import NeuralODE, uniform_latent, update


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def whole(net, full, ids):
    start = clock()
    recovered = torch.cat(
        [net.inv_sample(net.sample(x, N=8), N=8) for x in full.split(32768)]
    )
    seconds = clock() - start
    mask = torch.ones(len(full), device="cuda", dtype=torch.bool)
    mask[ids] = False
    err = (recovered - full).square().mean(1)
    if not torch.isfinite(err).all():
        raise ValueError("Invalid round trip")
    return dict(
        pixels=len(full),
        held_out=int(mask.sum()),
        seconds=seconds,
        train_rmse=err[~mask].mean().sqrt().item(),
        held_out_rmse=err[mask].mean().sqrt().item(),
    )


def run(x, batch, steps, seed):
    torch.manual_seed(seed)
    net = NeuralODE(3, "cuda", hidden=1024)
    z = uniform_latent(3, len(x)).cuda()
    row = {}
    for phase in ["rf", "reflow"]:
        if phase == "reflow":
            start = clock()
            z = torch.cat([net.sample(chunk, N=100) for chunk in x.split(32768)])
            row["target_s"] = clock() - start
        opt = torch.optim.Adam(net.parameters(), lr=5e-4)
        for i in range(steps + 20):
            if i == 20:
                start = clock()
            loss = update(net, opt, x, z, batch, phase == "reflow")
        row[phase + "_s"] = (clock() - start) / steps
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
    row["seconds_per_image"] = 50000 * (row["rf_s"] + row["reflow_s"]) + row["target_s"]
    return net, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("data/train.zip"))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("results/rf_timing.json"))
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        steps=a.steps,
        results=[],
    )
    with zipfile.ZipFile(a.archive) as z:
        with z.open("DIV2K_train_HR/0001.png") as f, Image.open(f) as im:
            im = im.convert("RGB")
    pixels = np.array(im).reshape(-1, 3)
    ids = np.random.default_rng(43).choice(len(pixels), 528**2, replace=False)
    resize = np.array(im.resize((528, 528), Image.Resampling.BILINEAR)).reshape(-1, 3)
    full = torch.from_numpy(pixels).cuda().float() / 255
    inputs = dict(
        resize=torch.from_numpy(resize).cuda().float() / 255,
        sample=full[torch.tensor(ids, device="cuda")],
    )
    for batch in [51200, 2048]:
        for rep in range(a.repeats):
            for name in list(inputs)[:: 1 if rep % 2 == 0 else -1]:
                net, row = run(inputs[name], batch, a.steps, 42 + rep)
                row.update(batch=batch, mode=name, repeat=rep)
                if name == "sample" and rep == 0 and batch == 51200:
                    data["sanity_check"] = whole(
                        net, full, torch.tensor(ids, device="cuda")
                    )
                data["results"].append(row)
                print(json.dumps(row), flush=True)
    for batch in [51200, 2048]:
        for name in inputs:
            s = np.median(
                [
                    r["seconds_per_image"]
                    for r in data["results"]
                    if r["mode"] == name and r["batch"] == batch
                ]
            )
            print(batch, name, s, s * 800 / 3600, s * 5826 / 86400)
    print(data["sanity_check"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
