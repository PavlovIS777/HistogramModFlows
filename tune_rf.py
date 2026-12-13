"""Measure both training stages and select a group size on the current GPU."""

import argparse
import gc
from pathlib import Path
import statistics
import time

import torch
from bench import Flows
from fast_rf import Runner
from train_teachers import atomic


def measure(batch, group, bf16, graph, steps):
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    x = torch.rand(group, 528**2, 3, device="cuda")
    z = torch.rand_like(x)
    model = Flows(group, 1024, "cuda")
    cfg = dict(batch=batch, lr=5e-4, bf16=bf16, graph=graph)
    times = []
    for paired in (False, True):
        # The second phase times paired indexing and backward with fixed endpoints.
        runner = Runner(model, x, z, cfg, paired)
        for _ in range(10):
            runner.step()
        torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            for _ in range(steps):
                loss = runner.step()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) / steps)
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Nonfinite benchmark")
        times.append(statistics.median(samples))
        del runner
    sec = sum(times) * 50000 / group
    return dict(
        batch=batch,
        group=group,
        bf16=bf16,
        graph=graph,
        rf_ms=times[0] * 1000,
        reflow_ms=times[1] * 1000,
        peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
        updates_s=100000 / sec,
        hours800=sec * 800 / 3600,
        days5826=sec * 5826 / 86400,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", type=int, nargs="+", default=[512, 2048, 8192, 51200])
    p.add_argument("--groups", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--compare-bf16", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/tuning.json"))
    a = p.parse_args()
    if min(a.steps, *a.groups, *a.batches) < 1 or max(a.batches) > 528**2:
        p.error("Invalid sizes")
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.parent.mkdir(parents=True, exist_ok=True)
    stream = torch.cuda.Stream()
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        steps=a.steps,
        results=[],
        best={},
    )
    print(report["gpu"], "projected times exclude targets, I/O and CNN", flush=True)
    with torch.cuda.stream(stream):
        for batch in a.batches:
            for bf16 in [False, True] if a.compare_bf16 else [False]:
                key = str(batch) + ("_bf16" if bf16 else "_fp32")
                for group in sorted(set(a.groups)):
                    gc.collect()
                    torch.cuda.empty_cache()
                    if (
                        group * batch > max(batch, 819200 if batch == 51200 else 262144)
                        or group * (batch * 1024 * 20 + 12000000)
                        > torch.cuda.mem_get_info()[0] * 0.75
                    ):
                        continue
                    row = measure(batch, group, bf16, not a.eager, a.steps)
                    print(
                        f"{key} x{group}  {row['updates_s']:.0f} updates/s  {row['hours800']:.2f} h/800  {row['days5826']:.2f} d/5826  {row['peak_mib']} MiB",
                        flush=True,
                    )
                    report["results"].append(row)
                    if (
                        key not in report["best"]
                        or row["updates_s"] > report["best"][key]["updates_s"]
                    ):
                        report["best"][key] = row
                    atomic(a.out, report)
    for key, row in report["best"].items():
        print(
            key,
            "python a100.py reproduce --fast --batch",
            row["batch"],
            "--group",
            row["group"],
            "--bf16" if row["bf16"] else "",
            "--eager" if a.eager else "",
            "--out results/" + key,
        )
    if not report["results"]:
        raise RuntimeError("Insufficient free GPU memory")


if __name__ == "__main__":
    main()
