"""Diagnostic only. Refresh B6 BatchNorm moments using the training split."""

import json
from pathlib import Path
import torch

from encoders import load_encoder
from train_encoder import load_bank
from teacher_bank import fingerprint


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    root = Path("results/encoder_pilot")
    bank = Path("results/bank")
    path = root / "b6" / "encoder.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["config"]["bank_sha256"] != fingerprint(bank / "manifest.json"):
        raise ValueError("Training bank mismatch")
    rgb = load_bank(bank, "b6")["features"]
    net = load_encoder(path, "cuda")
    for layer in net.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    for x in rgb.split(16):
        net(x.cuda().float() / 255)
    out = root / "b6_bn"
    out.mkdir(exist_ok=True)
    ck["model"] = net.cpu().state_dict()
    ck["calibration"] = dict(images=len(rgb), batch=16)
    torch.save(ck, out / "encoder.pt")
    print(json.dumps(ck["calibration"]))


if __name__ == "__main__":
    main()
