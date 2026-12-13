"""Independent RGB rectified flows, one parameter slice per image."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn


class Flows(nn.Module):
    def __init__(self, count, hidden, device):
        super().__init__()
        def param(i, j, fan):
            x = torch.empty(count, i, j, device=device)
            return nn.Parameter(x.uniform_(-fan**-.5, fan**-.5))
        self.w = param(4, hidden, 4)
        self.b = param(1, hidden, 4)
        self.v = param(hidden, 3, hidden)
        self.c = param(1, 3, hidden)

    def forward(self, x, t):
        z = torch.cat((x, t), -1)
        h = torch.baddbmm(self.b, z, self.w).tanh()
        return torch.baddbmm(self.c, h, self.v)


def pixels(folder, count, device):
    if folder:
        from PIL import Image
        import numpy as np
        files = sorted(p for p in Path(folder).rglob('*')
                       if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
        if len(files) < count:
            raise ValueError(f'Need {count} images, found {len(files)}')
        rows = []
        for p in files[:count]:
            with Image.open(p) as im:
                rows.append(np.array(im.convert('RGB').resize((528, 528), Image.Resampling.BILINEAR)))
        return torch.tensor(np.stack(rows), device=device).view(count, -1, 3).float()/255
    # Distinct bounded RGB mixtures for a portable timing workload.
    g = torch.Generator().manual_seed(7)
    centers = torch.rand(count, 8, 3, generator=g)
    noise = torch.randn(count, 528**2//8, 8, 3, generator=g)
    return (centers[:, None] + noise*.07).clamp(0, 1).view(count, -1, 3).to(device)


def pick(x, idx):
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, 3))


@torch.no_grad()
def transport(model, x, steps, chunk=1024):
    out = []
    for z in x.split(chunk, 1):
        for i in range(steps):
            z = z + model(z, torch.full_like(z[..., :1], i/steps))/steps
        out.append(z)
    return torch.cat(out, 1)


def run(a, data, n, h, batch):
    dev = data.device
    cuda = dev.type == 'cuda'
    torch.manual_seed(a.seed)
    model = Flows(n, h, dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, fused=cuda)
    x = data[:n]
    target = None

    def step():
        idx = torch.randint(x.size(1), (n, batch), device=dev)
        start = pick(x, idx)
        end = torch.rand_like(start) if target is None else pick(target, idx)
        t = torch.rand_like(start[..., :1])
        opt.zero_grad(set_to_none=True)
        error = model(torch.lerp(start, end, t), t) - (end-start)
        # Sum over independent models, mean over pixels and channels.
        loss = error.square().mean((1, 2)).sum()
        loss.backward()
        opt.step()
        return loss.detach()/n

    def sync():
        if cuda:
            torch.cuda.synchronize()

    tag = dict(flows=n, hidden=h, pixels=batch)
    if a.quality:
        g = torch.Generator(device=dev).manual_seed(123)
        test = pick(x, torch.randint(x.size(1), (n, 2048), generator=g, device=dev))
        ref = torch.rand(test.shape, generator=g, device=dev)
        dirs = torch.nn.functional.normalize(torch.randn(32, 3, generator=g, device=dev), dim=1)
        def sw(y):
            return ((y @ dirs.T).sort(1).values-(ref @ dirs.T).sort(1).values).abs().mean((1, 2))
        begin = time.perf_counter()
        def evaluate(i):
            y = test if i == 0 else transport(model, test, 8)
            row = dict(tag, steps=i, sw1=sw(y).tolist(), elapsed_s=time.perf_counter()-begin)
            print(row, flush=True)
            return row
        rows = [evaluate(0)]
        previous = 0
        for stop in a.quality:
            if stop <= previous:
                raise ValueError('Use increasing positive checkpoints')
            for _ in range(stop-previous):
                step()
            rows.append(evaluate(stop))
            previous = stop
        if a.reflow:
            target = transport(model, x, 100)
            sync()
            generated = time.perf_counter()-begin
            opt = torch.optim.Adam(model.parameters(), lr=5e-4, fused=cuda)
            for _ in range(a.reflow):
                step()
            final = evaluate(previous+a.reflow)
            final['target_s'] = generated-rows[-1]['elapsed_s']
            final['capacity'] = n*int(a.hours*3600*(1-a.reserve)/final['elapsed_s'])
            rows.append(final)
        return rows

    for _ in range(a.warmup):
        step()
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(a.repeat):
        start_time = time.perf_counter()
        for _ in range(a.steps):
            loss = step()
        sync()
        times.append((time.perf_counter()-start_time)/a.steps)
        if not math.isfinite(loss.item()):
            raise ValueError('Nonfinite loss')
    secs = statistics.median(times)
    row = dict(tag, ms=round(1000*secs, 4), updates_s=round(n/secs, 2),
               capacity=n*int(a.hours*3600*(1-a.reserve)/(secs*a.budget)),
               peak_MiB=round(torch.cuda.max_memory_allocated()/2**20) if cuda else None,
               seconds_per_step=times)
    print({k:v for k,v in row.items() if k!='seconds_per_step'}, flush=True)
    return [row]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images')
    p.add_argument('--reflow', type=int, default=0, help='Additional paired steps after last quality checkpoint')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    for key, default in [('flows',[1,4,8]), ('hidden',[1024]), ('pixels',[512]), ('quality',None)]:
        p.add_argument('--'+key, type=int, nargs='+', default=default)
    for key, val in dict(seed=42, steps=100, warmup=20, repeat=3, hours=8., budget=100000, reserve=.2).items():
        p.add_argument('--'+key, type=type(val), default=val)
    p.add_argument('--out', default='results/run.json')
    a = p.parse_args()
    if a.reflow < 0 or (a.reflow and not a.quality):
        p.error('Positive --reflow requires --quality')
    if min(a.flows+a.hidden+a.pixels+[a.steps,a.repeat,a.budget,a.hours])<=0 or not 0<=a.reserve<1:
        p.error('Positive sizes required and reserve must be in [0,1)')
    gpu = torch.cuda.get_device_name() if a.device=='cuda' else None
    print(platform.system(), torch.__version__, gpu, flush=True)
    report = dict(args=vars(a).copy(), torch=torch.__version__, gpu=gpu, os=platform.system(),
                  python=platform.python_version(), cuda=torch.version.cuda, results=[])
    report['args']['images'] = Path(a.images).name if a.images else None
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = pixels(a.images, max(a.flows), a.device)
    for h in a.hidden:
        for b in a.pixels:
            for n in a.flows:
                try:
                    report['results'].extend(run(a,data,n,h,b))
                except torch.cuda.OutOfMemoryError:
                    print('OOM', n,h,b,flush=True)
                    report['results'].append(dict(flows=n,hidden=h,pixels=b,oom=True))
                path.write_text(json.dumps(report,indent=2),encoding='utf8')
                if gpu:
                    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
