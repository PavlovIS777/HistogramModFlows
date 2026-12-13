"""Factorial test: shuffle encoder inputs independently, never the source of the transfer."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
import torchvision

from permutation import Encoder, NeuralODE, encode_input, tensor, shuffle, probes, image, sw1
from prepare import check, WEIGHTS, VALID


def levels(rgb, seed, number, rep):
    gen = np.random.default_rng([seed, number, rep])
    order = gen.permutation(len(rgb))
    for k in range(11):
        yield shuffle(rgb, order, k/10, gen)


def exact(x, y):
    costs = cdist(x, y)
    i, j = linear_sum_assignment(costs)
    return costs[i, j].mean()


def fields(model, flow, rgb, samples, number, rep, a):
    weights, changes = [], []
    for k, perm in enumerate(levels(rgb, a.seed, number, rep)):
        params = model(tensor(perm, a.device)).flatten()
        weights.append(params)
        flow.set_weights(params)
        if k == 0:
            q, t = probes(flow, samples[:1024])
            v = flow(q, t)
        changes.append((flow(q, t)-v).square().sum(1).mean().sqrt())
    return torch.stack(weights), torch.stack(changes)


@torch.inference_mode()
def run(a):
    dev = a.device
    model = Encoder(8195, 4, 1024, 3, dev).eval()
    model.load_state_dict(torch.load('data/b6.pt', weights_only=True, map_location='cpu'))
    flow = NeuralODE(3, dev, hidden=1024).eval()
    rng = np.random.default_rng(a.seed)
    dirs = torch.nn.functional.normalize(
        torch.tensor(rng.normal(size=(64, 3)), dtype=torch.float32, device=dev), dim=1).T
    with zipfile.ZipFile('data/valid.zip') as archive, (a.out/'raw.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['style','content','rep','a','b','velocity_a','velocity_b','cube_sw1',
                         'rmse255','sw1','cube_w1','w1','noise_sw1','input_sw1'])
        for j in range(a.pairs):
            b, c = 801+j, 851+j
            style, content = image(archive, b), image(archive, c)
            rgb_b, rgb_a = encode_input(style), encode_input(content)
            x = torch.from_numpy(rgb_b[rng.choice(len(rgb_b),4096,replace=False)]).to(dev)
            original = np.asarray(content).reshape(-1,3)
            src = torch.tensor(original[rng.choice(len(original),4096,replace=False)],
                               device=dev,dtype=torch.float32)/255
            uniform = np.random.default_rng([a.seed,c,999]).random((2,4096,3), dtype=np.float32)
            u, u2 = torch.from_numpy(uniform).to(dev)
            ref, cube = [(arr @ dirs).sort(0).values for arr in (x,u)]
            noise = sw1(u2,cube,dirs).item()
            raw = sw1(src,ref,dirs).item()
            ref512 = x[:512].cpu().numpy()
            for rep in range(a.repeats):
                wa, va = fields(model,flow,rgb_a,src,c,rep,a)
                wb, vb = fields(model,flow,rgb_b,x,b,rep,a)
                if rep == 0:
                    np.savez(a.out/f'{b}.npz', wa=wa.cpu().numpy(), wb=wb.cpu().numpy())
                va, vb = va.tolist(), vb.tolist()
                for i, weights in enumerate(wa):
                    flow.set_weights(weights)
                    z = flow.sample(src,N=8)
                    d = sw1(z,cube,dirs).item()
                    wz = exact(z[:512].cpu().numpy(),uniform[0,:512]) if i in (0,10) else ''
                    for k, style_weights in enumerate(wb):
                        flow.set_weights(style_weights)
                        y = flow.inv_sample(z,N=8).clip(0,1)
                        if i==k==0:
                            base = y
                        rmse, dist = torch.stack([(y-base).square().mean().sqrt()*255,
                                                 sw1(y,ref,dirs)]).tolist()
                        wy = exact(y[:512].cpu().numpy(),ref512) if k in (0,10) and wz!='' else ''
                        writer.writerow([b,c,rep,i/10,k/10,va[i],vb[k],d,rmse,dist,wz,wy,noise,raw])
                f.flush()
            print(f'Completed {j+1}/{a.pairs}',flush=True)


@torch.inference_mode()
def gallery(a):
    flow = NeuralODE(3,a.device,hidden=1024).eval()
    with zipfile.ZipFile('data/valid.zip') as archive:
        for j in range(a.examples):
            b,c = 801+j,851+j
            folder = a.out/str(b)
            folder.mkdir(exist_ok=True)
            content = image(archive,c)
            for number,im,key in [(c,content,'a'),(b,image(archive,b),'b')]:
                for k,rgb in enumerate(levels(encode_input(im),a.seed,number,0)):
                    arr = np.rint(rgb.reshape(528,528,3)*255).astype(np.uint8)
                    Image.fromarray(arr).save(folder/f'{key}{k}.png',compress_level=1)
            content.thumbnail((a.size,a.size))
            content.save(folder/'content.png')
            src = torch.tensor(np.asarray(content).reshape(-1,3),device=a.device,dtype=torch.float32)/255
            with np.load(a.out/f'{b}.npz') as cache:
                wa,wb = [torch.from_numpy(cache[key]).to(a.device) for key in ('wa','wb')]
            for i,w in enumerate(wa):
                flow.set_weights(w)
                z = torch.cat([flow.sample(q,N=8) for q in src.split(16384)])
                for k,v in enumerate(wb):
                    flow.set_weights(v)
                    y = torch.cat([flow.inv_sample(q,N=8) for q in z.split(16384)])
                    arr = y.clip(0,1).mul(255).byte().cpu().numpy()
                    Image.fromarray(arr.reshape(content.height,content.width,3)).save(
                        folder/f'{i}-{k}.png',compress_level=1)
            print(f'Rendered {j+1}/{a.examples}',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', type=int, default=20, choices=range(1,51))
    p.add_argument('--examples', type=int, default=20)
    p.add_argument('--size', type=int, default=320)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=Path('results/joint'))
    p.add_argument('--render-only', action='store_true')
    a = p.parse_args()
    check(Path('data/valid.zip'), VALID)
    a.out.mkdir(exist_ok=True,parents=True)
    config = a.out/'run.json'
    if a.render_only:
        settings = json.loads(config.read_text())
        a.seed,a.pairs = settings['seed'],settings['pairs']
    else:
        if a.repeats<1:
            p.error('Positive repeats required')
        check(Path('data/b6.pt'), WEIGHTS)
        config.write_text(json.dumps(dict(vars(a),torch=torch.__version__,torchvision=torchvision.__version__,
                                          checkpoint=WEIGHTS),default=str,indent=2))
        run(a)
    a.examples = min(a.examples,a.pairs)
    gallery(a)
