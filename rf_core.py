"""Common implementation of independent RF teachers and diagnostic measurements."""
import numpy as np
from PIL import Image
import torch

from bench import pick, transport


def load_images(archive, ids, device):
    rows = []
    for number in ids:
        if 'index.json' in archive.NameToInfo and f'rgb/{number:04d}.bin' in archive.NameToInfo:
            rows.append(np.frombuffer(archive.read(f'rgb/{number:04d}.bin'),dtype=np.uint8).reshape(528,528,3))
            continue
        with archive.open(f'DIV2K_train_HR/{number:04d}.png') as f, Image.open(f) as im:
            rows.append(np.asarray(im.convert('RGB').resize((528,528),Image.Resampling.BILINEAR)))
    return torch.tensor(np.stack(rows), device=device).view(len(rows),-1,3).float()/255


def optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=5e-4, fused=model.w.is_cuda)


def train_step(model, opt, x, batch, target=None):
    idx = torch.randint(x.size(1), (len(x),batch), device=x.device)
    start = pick(x, idx)
    end = torch.rand_like(start) if target is None else pick(target, idx)
    t = torch.rand_like(start[..., :1])
    opt.zero_grad(set_to_none=True)
    error = model(torch.lerp(start,end,t), t) - (end-start)
    loss = error.square().mean((1,2)).sum()
    loss.backward()
    opt.step()
    return loss.detach()/len(x)


@torch.no_grad()
def flatten(model):
    # Ordering of vendor.modflows.neural_ode.NeuralODE.set_weights
    return torch.cat([z.flatten(1) for z in (
        model.w.transpose(1,2), model.b, model.v.transpose(1,2), model.c)],1)


@torch.no_grad()
def inverse(model, z, steps=8, chunk=1024):
    result = []
    for y in z.split(chunk,1):
        for i in range(steps):
            y = y - model(y, torch.full_like(y[...,:1],1-i/steps))/steps
        result.append(y)
    return torch.cat(result,1)


@torch.no_grad()
def evaluate(model, x):
    # Fixed independent draws from each image. No global RNG side effects.
    g = torch.Generator(device=x.device).manual_seed(134)
    idx = torch.randint(x.size(1), (len(x),4096), generator=g,device=x.device)
    src = pick(x,idx)
    ref = torch.rand(src.shape, generator=g,device=x.device)
    dirs = torch.nn.functional.normalize(torch.randn(64,3,device=x.device,generator=g),dim=1).T
    def sw(a,b):
        return ((a@dirs).sort(1).values-(b@dirs).sort(1).values).abs().mean((1,2))
    z = transport(model,src,8)
    # Row j receives colors from source j-1 and uses style j.
    y = inverse(model,z.roll(1,0)).clip(0,1)
    back = inverse(model,z)
    return dict(cube_sw1=sw(z,ref).tolist(), transfer_sw1=sw(y,src).roll(-1).tolist(),
                cycle_rmse=(back-src).square().mean((1,2)).sqrt().tolist(),
                outside=((z<0)|(z>1)).any(2).float().mean(1).tolist())
