"""Two input representations, one histogram encoder and a held-out comparison."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch

from encoders import load_encoder
from evaluate_encoders import evaluate, options
from teacher_bank import fingerprint
from train_encoder import arguments, fit, load_bank
from train_teachers import atomic

PACKS = {"resize": Path("data/div2k528.zip"), "sample": Path("data/sample528.zip")}
BRANCHES = tuple(PACKS)


def check_inputs():
    import zipfile

    keys = []
    for name, pack in PACKS.items():
        with zipfile.ZipFile(pack) as z:
            index = json.loads(z.read("index.json"))
            if index["source"] != ("DIV2K" if name == "resize" else "DIV2K-sample"):
                raise ValueError(f"Wrong preprocessing in {pack}")
            keys.append([(r["id"], r["image_sha256"]) for r in index["rows"]])
    if keys[0] != keys[1]:
        raise ValueError("Mismatched train images")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def setup_rf(root, branch, smoke):
    cmd = [
        sys.executable,
        "a100.py",
        "reproduce",
        "--fast",
        "--batch",
        "2048",
        "--group",
        "64",
        "--archive",
        str(PACKS[branch]),
        "--until",
        "bank",
        "--out",
        str(root / branch / "teachers"),
    ]
    if smoke:
        cmd.append("--smoke")
    subprocess.run(cmd, check=True)


def dataset(root, branch, smoke):
    count = 2 if smoke else 800
    folder = root / branch / "teachers/bank"
    manifest = folder / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("Run study.py teachers before distillation")
    spec = read(manifest)["config"]["teacher"]
    import zipfile
    import hashlib

    with zipfile.ZipFile(PACKS[branch]) as z:
        if hashlib.sha256(z.read("index.json")).hexdigest() != spec["index_sha256"]:
            raise ValueError("Wrong bank for this preprocessing mode")
    if (
        spec["count"] != count
        or spec["source"] != "reproduce"
        or spec["steps"] != (8 if smoke else 50000)
    ):
        raise ValueError("Unexpected teacher source or budget")
    bank = load_bank(folder, "conv16")
    return {k: v.cuda() for k, v in bank.items()}, fingerprint(manifest)


def trial(root, branch, data, batch, lr, steps, smoke):
    name = f"b{batch}_lr{lr:g}"
    folder = root / branch / name
    out = folder / f"dev_{steps}"
    done = out / "trial.json"
    if done.exists():
        row = read(done)
        if row["source"] != data[1] or fingerprint(out / "encoder.pt") != row["sha256"]:
            raise ValueError("Changed inputs or checkpoint")
        return row
    flags = [
        "conv16",
        "--batch",
        batch,
        "--micro",
        batch,
        "--lr",
        lr,
        "--steps",
        steps,
        "--every",
        1000,
        "--log-every",
        500,
        "--out",
        folder,
        "--device",
        "cuda",
        "--pixels",
        1024,
    ]
    print(branch, name, steps, flush=True)
    fit(arguments(list(map(str, flags))), dataset=data)
    out.mkdir(exist_ok=True)
    ck = out / "encoder.pt"
    shutil.copyfile(folder / "encoder.pt", ck)
    opts = options(
        [
            str(ck),
            "--split",
            "dev",
            "--pairs",
            "2" if smoke else "50",
            "--examples",
            "0",
            "--out",
            str(out),
        ]
    )
    opts.original = True
    opts.sample_input = branch == "sample"
    metrics = evaluate(load_encoder(ck, "cuda"), opts)
    row = dict(
        batch=batch,
        lr=lr,
        step=steps,
        source=data[1],
        sha256=fingerprint(ck),
        path=ck.relative_to(root).as_posix(),
        **metrics,
    )
    atomic(done, row)
    print(branch, name, steps, "dev", metrics, flush=True)
    return row


def paired_trials(root, grid, smoke):
    runs = {key: {} for key in grid}
    for branch in BRANCHES:
        data = dataset(root, branch, smoke)
        for key in grid:
            try:
                runs[key][branch] = trial(root, branch, data, *key, smoke)
            except FloatingPointError as exc:
                print("Diverged", branch, key, exc, flush=True)
        del data
        torch.cuda.empty_cache()
    candidates = []
    for (batch, lr, step), results in runs.items():
        if len(results) == 2:
            score = sum(r["style_sw1"] for r in results.values()) / 2
            candidates.append(
                dict(batch=batch, lr=lr, step=step, score=score, results=results)
            )
    if not candidates:
        raise RuntimeError("No complete stable candidate")
    return candidates


def optimize(root, smoke, full):
    grid = (
        [(2, 1e-4, 2)]
        if smoke
        else [(b, lr, 2000) for b in (8, 32) for lr in (3e-5, 1e-4)]
    )
    scores = paired_trials(root, grid, smoke)
    best = min(scores, key=lambda r: r["score"])
    atomic(root / "selection.json", dict(winner=best, trials=scores))
    print("Selected", best["batch"], best["lr"], best["score"], flush=True)
    if not full:
        return
    steps = [4] if smoke else [10000, 20000, 30000]
    candidates = [best] + paired_trials(
        root, [(best["batch"], best["lr"], s) for s in steps], smoke
    )
    winner = min(candidates, key=lambda r: r["score"])
    for branch, row in winner["results"].items():
        tmp = root / branch / "best.tmp"
        shutil.copyfile(root / row["path"], tmp)
        tmp.replace(root / branch / "best.pt")
        atomic(root / branch / "final.json", dict(winner=row))
    atomic(root / "final.json", dict(winner=winner, checkpoints=candidates))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["teachers", "tune", "train", "test", "all", "smoke"]
    )
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error("CUDA GPU required")
    print(torch.cuda.get_device_name(), flush=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    smoke = args.stage == "smoke"
    root = Path("results/palette_smoke" if smoke else "results/palette")
    root.mkdir(exist_ok=True, parents=True)
    check_inputs()
    if args.stage in ("teachers", "all", "smoke"):
        for branch in BRANCHES:
            setup_rf(root, branch, smoke)
    if args.stage in ("tune", "train", "all", "smoke"):
        optimize(root, smoke, args.stage != "tune")
    if args.stage in ("test", "all", "smoke"):
        from study_test import compare

        compare(root, smoke)


if __name__ == "__main__":
    main()
