"""Permutation test of the official ModFlows B6 (no training)."""
import argparse
import csv
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision

from vendor.modflows.encoder import Encoder, enc_preprocess
from vendor.modflows.neural_ode import NeuralODE
from prepare import check, WEIGHTS


def shuffle(rgb, order, fraction, rng):
    idx = order[:int(len(order)*fraction)]
    out = rgb.copy()
    out[idx] = rgb[rng.permutation(idx)]
    return out


def encode_input(im):
    # Preserve the upstream HWC byte order, including its nonstandard reshape.
    return enc_preprocess(im).reshape(-1, 3).numpy()


def tensor(rgb, dev):
    return torch.from_numpy(rgb).reshape(1, 3, 528, 528).to(dev)


def image(archive, number):
    with archive.open(f'DIV2K_valid_HR/{number:04d}.png') as f:
        return Image.open(f).convert('RGB')


def probes(flow, z):
    inputs, times = [], []
    for i in range(8):
        t = torch.full_like(z[:, :1], i/8)
        inputs.append(z)
        times.append(t)
        z = z + flow(z, t)/8
    return torch.cat(inputs), torch.cat(times)


def sw1(x, sorted_ref, directions):
    return ((x @ directions).sort(0).values - sorted_ref).abs().mean()


def render(flow, z, size, path):
    pixels = torch.cat([flow.inv_sample(part, N=8) for part in z.split(8192)])
    arr = pixels.clip(0, 1).mul(255).byte().cpu().numpy()
    Image.fromarray(arr.reshape(size[1], size[0], 3)).save(path)


@torch.inference_mode()
def experiment(a, writer, archive):
    dev = a.device
    model = Encoder(8195, 4, 1024, 3, dev).eval()
    model.load_state_dict(torch.load('data/b6.pt', weights_only=True, map_location='cpu'))
    flow = NeuralODE(3, dev, hidden=1024).eval()
    rng = np.random.default_rng(a.seed)
    directions = torch.nn.functional.normalize(
        torch.tensor(rng.normal(size=(64, 3)), dtype=torch.float32, device=dev), dim=1).T
    for j in range(a.pairs):
        b, c = 801+j, 851+j
        style, content = image(archive, b), image(archive, c)
        rgb = encode_input(style)
        x = torch.from_numpy(rgb[rng.choice(len(rgb), 4096, replace=False)]).to(dev)
        ref = (x @ directions).sort(0).values
        flow.set_weights(model(tensor(encode_input(content), dev)).flatten())
        original = np.asarray(content).reshape(-1, 3)
        samples = torch.tensor(original[rng.choice(len(original), 4096, replace=False)],
                               device=dev, dtype=torch.float32)/255
        latent = flow.sample(samples, N=8)
        if j < a.examples:
            style.thumbnail((448, 448))
            content.thumbnail((448, 448))
            style.save(a.out/f'{b}_style.png')
            content.save(a.out/f'{b}_content.png')
            preview = torch.tensor(np.asarray(content).reshape(-1,3), device=dev, dtype=torch.float32)/255
            full_z = torch.cat([flow.sample(q, N=8) for q in preview.split(8192)])
        flow.set_weights(model(tensor(rgb, dev)).flatten())
        q, t = probes(flow, x[:1024])
        baseline = flow(q, t)
        output = flow.inv_sample(latent, N=8).clip(0, 1)
        for rep in range(a.repeats):
            gen = np.random.default_rng([a.seed, b, rep])
            order = gen.permutation(len(rgb))
            for k in range(11):
                p = k/10
                perm = shuffle(rgb, order, p, gen)
                flow.set_weights(model(tensor(perm, dev)).flatten())
                change = flow(q, t) - baseline
                y = flow.inv_sample(latent, N=8).clip(0, 1)
                metrics = torch.stack([change.square().sum(1).mean().sqrt(),
                                       (y-output).square().mean().sqrt(),
                                       sw1(y, ref, directions), sw1(samples, ref, directions)])
                if not torch.isfinite(metrics).all() or (not k and metrics[:2].max() > 1e-5):
                    raise RuntimeError(f'Invalid metrics at {b} {rep} {p}: {metrics}')
                writer.writerow([b, c, rep, p, *metrics.tolist()])
                if j < a.examples and rep == 0:
                    rgb8 = np.rint(perm.reshape(528, 528, 3)*255).astype(np.uint8)
                    Image.fromarray(rgb8).save(a.out/f'{b}_shuffle{k}.png', compress_level=1)
                    render(flow, full_z, content.size, a.out/f'{b}_p{k}.png')
        print(f'{j+1}/{a.pairs} style {b}, content {c}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=int, default=10, choices=range(1,51))
    parser.add_argument('--examples', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out', type=Path, default=Path('results/permutation'))
    a = parser.parse_args()
    if a.repeats < 1:
        parser.error('positive repeats required')
    check(Path('data/b6.pt'), WEIGHTS)
    a.out.mkdir(exist_ok=True, parents=True)
    metadata = dict(vars(a), torch=torch.__version__, torchvision=torchvision.__version__,
                    gpu=torch.cuda.get_device_name() if a.device=='cuda' else None,
                    python=platform.python_version(), checkpoint_sha256=WEIGHTS)
    (a.out/'run.json').write_text(json.dumps(metadata, default=str, indent=2))
    with zipfile.ZipFile('data/valid.zip') as archive, (a.out/'raw.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['style','content','rep','alpha','velocity','rmse','sw1','input_sw1'])
        experiment(a, writer, archive)


if __name__ == '__main__':
    main()
