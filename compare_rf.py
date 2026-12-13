"""Compare exported RFs on a small, fixed ring of the same training images."""

import argparse
from pathlib import Path
import zipfile
import json

import torch

from bench import Flows
import rf_core as rf
from teacher_bank import read_teacher
from train_teachers import atomic


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--archive", type=Path, default=Path("data/div2k528.zip"))
    p.add_argument("--out", type=Path, default=Path("results/rf_comparison.json"))
    a = p.parse_args()
    if not 2 <= a.count <= 32:
        p.error("Use a pilot with 2 to 32 images")
    ids = list(range(1, a.count + 1))
    with zipfile.ZipFile(a.archive) as z:
        x = rf.load_images(z, ids, "cuda")
        records = json.loads(z.read("index.json"))["rows"]
    report = {}
    for folder in a.folders:
        items = [read_teacher(folder / f"{i:04d}.pt", i) for i in ids]
        for i, item in enumerate(items):
            if item.get("record") != records[i]:
                raise ValueError(f"Image mismatch at {i + 1}")
        w = torch.stack([item["theta"] for item in items]).cuda()
        model = Flows(len(ids), 1024, "cuda")
        for param, v in zip(model.parameters(), w.split([4096, 1024, 3072, 3], 1)):
            param.copy_(v.view(len(ids), param.size(2), param.size(1)).transpose(1, 2))
        torch.testing.assert_close(rf.flatten(model), w, atol=0, rtol=0)
        data = rf.evaluate(model, x)
        means = {key: sum(values) / len(values) for key, values in data.items()}
        print(folder, means)
        report[folder.as_posix()] = dict(
            mean=means,
            values=data,
            config=json.loads((folder / "config.json").read_text()),
        )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    atomic(a.out, report)


if __name__ == "__main__":
    main()
