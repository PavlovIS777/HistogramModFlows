"""Batched independent teachers with shared random indices and optional CUDA graphs."""

import time
import json
import torch

from bench import Flows, transport
from rf_core import flatten, load_images
from train_teachers import atomic, histograms
from teacher_bank import fingerprint


def draw(x, z, k, paired):
    # Identical indices across images, independent permutations of the two clouds.
    # Each teacher sees a uniform subset without replacement at every update.
    j = torch.randperm(x.size(1), device=x.device)[:k]
    i = j if paired else torch.randperm(x.size(1), device=x.device)[:k]
    return x.index_select(1, i), z.index_select(1, j)


def update(net, opt, x, z, k, paired, bf16):
    a, b = draw(x, z, k, paired)
    t = torch.rand_like(a[..., :1])
    q = t * b + (1 - t) * a
    opt.zero_grad(set_to_none=True)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        if len(x) == 1:
            # Use GEMM rather than strided batched GEMM for a single teacher.
            h = torch.nn.functional.linear(
                torch.cat([q[0], t[0]], 1), net.w[0].T, net.b[0, 0]
            ).tanh()
            pred = torch.nn.functional.linear(h, net.v[0].T, net.c[0, 0])[None]
        else:
            pred = net(q, t)
    losses = ((b - a) - pred.to(a.dtype)).square().mean((1, 2))
    losses.sum().backward()
    opt.step()
    return losses.detach()


class Runner:
    def __init__(self, net, x, z, cfg, paired, state=None):
        self.graph = None
        self.opt = torch.optim.Adam(
            net.parameters(), lr=cfg["lr"], fused=x.is_cuda, capturable=cfg["graph"]
        )
        if state is not None:
            self.opt.load_state_dict(state)
        self.args = (net, self.opt, x, z, cfg["batch"], paired, cfg["bf16"])
        self.use_graph = cfg["graph"]
        self.warm = 0

    def step(self):
        if not self.use_graph or self.warm < 4:
            self.warm += 1
            return update(*self.args)
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.loss = update(*self.args)
        self.graph.replay()
        return self.loss


def fit(x, ids, folder, cfg):
    first = ids[0]
    path = folder / f"group_{first:04d}.ckpt"
    pairs = folder / f"group_{first:04d}.pairs.pt"
    torch.manual_seed(cfg["seed"] + first - 1)
    net = Flows(len(ids), 1024, x.device)
    z = torch.rand_like(x)
    start = 0
    steps = cfg["steps"]
    opt_state = None
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["ids"] != ids or saved["config"] != cfg:
            raise ValueError("Incompatible group checkpoint")
        net.load_state_dict(saved["net"])
        start = saved["step"]
        if start > steps and start < 2 * steps:
            z = torch.load(pairs, map_location=x.device, weights_only=True)
        if start != steps:
            opt_state = saved["opt"]
        torch.set_rng_state(saved["rng"])
        if x.is_cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"])
    runner = None
    begin = time.monotonic()
    for s in range(start, 2 * steps):
        if s == steps:
            runner = None
            z = transport(net, x, 100, chunk=max(256, 65536 // len(ids)))
            if not torch.isfinite(z).all():
                raise FloatingPointError("Nonfinite Reflow targets")
            atomic(pairs, z)
        if runner is None:
            runner = Runner(net, x, z, cfg, s >= steps, opt_state)
            opt_state = None
        loss = runner.step()
        n = s + 1
        if n % 1000 == 0 or n in (steps, 2 * steps):
            if not torch.isfinite(loss).all():
                raise FloatingPointError(f"Bad loss in group {first}, step {n}")
            if n % 5000 == 0 or n in (steps, 2 * steps):
                atomic(
                    path,
                    dict(
                        ids=ids,
                        config=cfg,
                        step=n,
                        net=net.state_dict(),
                        opt=runner.opt.state_dict(),
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if x.is_cuda else None,
                    ),
                )
            rate = (n - start) * len(ids) / (time.monotonic() - begin)
            status = dict(
                first=first,
                group=len(ids),
                step=n,
                phase="rf" if n <= steps else "reflow",
                mean_loss=loss.mean().item(),
                updates_s=rate,
                eta_hours=(2 * steps * (cfg["count"] - first + 1) - len(ids) * n)
                / rate
                / 3600,
            )
            atomic(folder / "status.json", status)
            print(json.dumps(status), flush=True)
    return flatten(net).cpu()


def train_groups(archive, rows, folder, cfg):
    # Avoid capturing the default CUDA stream. The entire group runs on the same stream.
    device = torch.device(cfg["device"])
    stream = torch.cuda.Stream() if device.type == "cuda" else None
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream())
    for i in range(1, cfg["count"] + 1, cfg["group"]):
        ids = list(range(i, min(i + cfg["group"], cfg["count"] + 1)))
        if not all((folder / f"{j:04d}.pt").exists() for j in ids):
            with (
                torch.cuda.stream(stream) if stream is not None else torch.enable_grad()
            ):
                x = load_images(archive, ids, device)
                weights = fit(x, ids, folder, cfg)
                rgb = x.cpu()
                del x
            if not torch.isfinite(weights).all():
                raise FloatingPointError("Nonfinite parameter")
            for j, pixels, w in zip(ids, rgb, weights):
                dest = folder / f"{j:04d}.pt"
                if dest.exists():
                    continue
                state = folder / "state_dict" / dest.name
                a, b, c, d = w.clone().split([4096, 1024, 3072, 3])
                atomic(
                    state,
                    {
                        "layer_1.weight": a.view(1024, 4),
                        "layer_1.bias": b,
                        "layer_2.weight": c.view(3, 1024),
                        "layer_2.bias": d,
                    },
                )
                atomic(
                    dest,
                    dict(
                        metrics=dict(image_id=j),
                        theta=w.clone(),
                        hist=histograms(pixels),
                        state_sha256=fingerprint(state),
                        record=rows[j - 1],
                    ),
                )
        for suffix in ("ckpt", "pairs.pt"):
            (folder / f"group_{i:04d}.{suffix}").unlink(missing_ok=True)
        atomic(
            folder / "status.json",
            dict(completed=ids[-1], count=cfg["count"], phase="exported"),
        )
