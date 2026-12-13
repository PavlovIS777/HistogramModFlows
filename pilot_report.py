"""Evaluate saved pilot checkpoints on all directed image pairs and render examples."""
import csv
import json
from pathlib import Path
import argparse
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from rf_core import load_images
from vendor.modflows.neural_ode import NeuralODE


@torch.inference_mode()
def all_pairs(params, src, device, steps=8):
    flow = NeuralODE(3, device, hidden=1024)
    gen = torch.Generator(device=device).manual_seed(74)
    dirs = torch.nn.functional.normalize(torch.randn(64,3,device=device,generator=gen),dim=1).T
    refs = (src @ dirs).sort(1).values
    zs = []
    for weights,x in zip(params,src):
        flow.set_weights(weights)
        zs.append(flow.sample(x,N=steps))
    scores = []
    for j,w in enumerate(params):
        flow.set_weights(w)
        for i,z in enumerate(zs):
            if i==j:
                continue
            y = flow.inv_sample(z,N=steps).clip(0,1)
            scores.append((i,j,((y@dirs).sort(0).values-refs[j]).abs().mean().item()))
    return scores


@torch.inference_mode()
def examples(archive, weights, ids, device, path):
    flow = NeuralODE(3,device,hidden=1024)
    def photo(idx):
        with archive.open(f'DIV2K_train_HR/{ids[idx]:04d}.png') as f:
            im = Image.open(f).convert('RGB')
            im.thumbnail((300,240))
            return np.array(im)
    fig, axes = plt.subplots(4,len(weights)+2,figsize=(2.6*(len(weights)+2),8))
    for j,row in enumerate(axes):
        a,b = 2*j,2*j+1
        x,y = photo(a),photo(b)
        row[0].imshow(x)
        row[1].imshow(y)
        rgb = torch.tensor(x,device=device).float().view(-1,3)/255
        for ax,theta in zip(row[2:], weights.values()):
            flow.set_weights(theta[a])
            z = torch.cat([flow.sample(q,N=8) for q in rgb.split(8192)])
            flow.set_weights(theta[b])
            pred = torch.cat([flow.inv_sample(q,N=8) for q in z.split(8192)])
            ax.imshow(pred.view(x.shape).clip(0,1).cpu().numpy())
        for ax in row:
            ax.axis('off')
    for ax,title in zip(axes[0],['Content','Style',*weights]):
        ax.set_title(title,fontsize=11)
    fig.tight_layout(pad=.4)
    fig.savefig(path/'examples.jpg',dpi=125)
    plt.close(fig)


def write_csv(file, rows):
    with file.open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(a):
    dev = a.device
    path = a.out
    meta = json.loads((path/'config.json').read_text())
    ids = meta['ids']
    with zipfile.ZipFile(a.archive) as z:
        x = load_images(z,ids,dev)
    gen = torch.Generator().manual_seed(99)
    idx = torch.randint(x.size(1),(4096,),generator=gen)
    src = x[:,idx]
    checkpoints = sorted((json.loads(p.read_text()) for p in path.glob('b*/*.json')),
                         key=lambda r:(r['batch'],r['steps'],r['mode']!='rf'))
    summary,individual,pairs,solver = [],[],[],[]
    weights = {}
    for info in checkpoints:
        b,mode,step = info['batch'],info['mode'],info['steps']
        keys = dict(batch=b,mode=mode,steps=step)
        prefix = path/f'b{b}'
        cache = prefix/f'{mode}_{step}.pt'
        theta = torch.load(cache,map_location=dev,weights_only=True)['params']
        scores = all_pairs(theta,src,dev)
        for i,j,sw in scores:
            pairs.append(dict(**keys,source=ids[i],style=ids[j],sw1=sw))
        metrics = ['cube_sw1','cycle_rmse','outside']
        for j,number in enumerate(ids):
            individual.append(dict(**keys,id=number,**{k:info[k][j] for k in metrics}))
        summary.append(dict(**keys,seconds=info['seconds'],pair_seconds=info['pair_seconds'],
                            **{k:np.mean(info[k]) for k in metrics},
                            style_sw1=np.mean([v for _,_,v in scores])))
        if step==meta['milestones'][-1]:
            weights[f'{b} / '+('RF' if mode=='rf' else 'Reflow')] = theta
            for count in (1, 2, 4, 8, 16, 32):
                by_pair = scores if count == 8 else all_pairs(theta,src,dev,count)
                solver.append(dict(**keys,euler_steps=count,
                                   style_sw1=np.mean([v for _,_,v in by_pair])))
    if not summary:
        raise ValueError('No checkpoints found')
    write_csv(path/'summary.csv',summary)
    write_csv(path/'per_image.csv',individual)
    write_csv(path/'pairs.csv',pairs)
    if weights:
        write_csv(path/'solver.csv',solver)
        with zipfile.ZipFile(a.archive) as z:
            examples(z,weights,ids,dev,path)
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,key,title in zip(axes,['cube_sw1','style_sw1','cycle_rmse'],
                            ['Uniform cube SW1','Color transfer SW1 (56 pairs)','Round-trip RGB RMSE']):
        for b in sorted({r['batch'] for r in summary}):
            group = [r for r in summary if r['batch']==b]
            rf = [r for r in group if r['mode']=='rf']
            line, = ax.plot([r['steps'] for r in rf],[r[key] for r in rf],'-o',label=str(b),ms=4)
            for r in group:
                if r['mode']=='reflow':
                    ax.scatter(r['steps'],r[key],s=95,marker='*',color=line.get_color())
        ax.set(xscale='log',xlabel='Total updates',title=title)
        ax.grid(alpha=.18)
    axes[0].legend(title='Pixels / RF')
    fig.suptitle('DIV2K 0001–0008   /   8 Euler steps   /   circles: RF, stars: Reflow')
    fig.savefig(path/'curves.png',dpi=160)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=Path('data/train.zip'))
    p.add_argument('--out',type=Path,default=Path('results/pilot'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    report(p.parse_args())
