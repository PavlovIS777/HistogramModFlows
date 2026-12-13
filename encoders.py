"""ModFlows parameter predictors. Public input is contiguous BHWC RGB in [0,1]."""

import torch
from torch import nn
from vendor.modflows.encoder import Encoder


def velocity(theta, x, t):
    """Use exactly the flattening convention of the original NeuralODE."""
    w, b, v, c = theta.split([4096, 1024, 3072, 3], dim=1)
    q = torch.cat((x, t), dim=-1)
    h = torch.baddbmm(b[:, None], q, w.reshape(-1, 1024, 4).transpose(1, 2)).tanh()
    return torch.baddbmm(c[:, None], h, v.reshape(-1, 3, 1024).transpose(1, 2))


def hist(rgb, bins):
    r, g, b = (rgb.flatten(1, 2) * bins).long().clamp(0, bins - 1).unbind(-1)
    idx = (r * bins + g) * bins + b
    counts = rgb.new_zeros(len(rgb), bins**3, dtype=torch.float32)
    return counts.scatter_add_(
        1, idx, torch.ones_like(idx, dtype=torch.float32)
    ) / idx.size(1)


class HistogramEncoder(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.bins = bins
        self.net = nn.Sequential(
            nn.Linear(bins**3, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 8195),
        )

    def predict_hist(self, h):
        # Hellinger features have unit L2 norm before scaling.
        return self.net(h.sqrt() * self.bins**1.5)

    def forward(self, rgb):
        return self.predict_hist(hist(rgb, self.bins))


class HistogramConv3D(nn.Module):
    """Local filters in joint RGB space; keep the coarse 4x4x4 color grid."""

    bins = 16

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4**3, 512),
            nn.SiLU(),
            nn.Linear(512, 8195),
        )

    def predict_hist(self, h):
        return self.net((h.sqrt() * self.bins**1.5).reshape(-1, 1, 16, 16, 16))

    def forward(self, rgb):
        return self.predict_hist(hist(rgb, self.bins))


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(8195, 4, 1024, 3, "cpu")

    def forward(self, rgb):
        # Preserve upstream enc_preprocess's HWC reshape (not permute).
        return self.encoder(rgb.reshape(len(rgb), 3, 528, 528))


def build_encoder(kind):
    if kind == "b6":
        return ImageEncoder()
    if kind == "conv16":
        return HistogramConv3D()
    if kind in ("hist8", "hist16", "hist32"):
        return HistogramEncoder(int(kind[4:]))
    raise ValueError(f"Unsupported encoder: {kind}")


def load_encoder(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "kind" not in ck:
        from pathlib import Path
        from prepare import WEIGHTS, check

        check(Path(path), WEIGHTS)
        net = ImageEncoder()
        net.encoder.load_state_dict(ck)
        return net.to(device).eval()
    net = build_encoder(ck["kind"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval()
