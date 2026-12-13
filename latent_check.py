"""Diagnostic: do forward flows still agree on a common latent distribution?"""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from permutation import image, encode_input, sw1, NeuralODE


@torch.inference_mode()
def diagnose(folder, device):
    run = json.loads((folder/'run.json').read_text())
    flow = NeuralODE(3,device,hidden=1024).eval()
    rng = np.random.default_rng(run['seed'])
    dirs = torch.nn.functional.normalize(
        torch.tensor(rng.normal(size=(64,3)),device=device,dtype=torch.float32),dim=1).T
    with zipfile.ZipFile('data/valid.zip') as archive, (folder/'latent.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['style','content','a','b','latent_sw1','cube_a','cube_b'])
        for j in range(run['pairs']):
            b,c = 801+j,851+j
            style = encode_input(image(archive,b))
            source = np.asarray(image(archive,c)).reshape(-1,3)
            x = torch.from_numpy(style[rng.choice(len(style),4096,replace=False)]).to(device)
            src = torch.tensor(source[rng.choice(len(source),4096,replace=False)],
                               device=device,dtype=torch.float32)/255
            u = np.random.default_rng([run['seed'],c,999]).random((4096,3), dtype=np.float32)
            cube = (torch.from_numpy(u).to(device) @ dirs).sort(0).values
            def projections(weights, sample):
                values = []
                for theta in weights:
                    flow.set_weights(theta)
                    z = flow.sample(sample, N=8)
                    values.append((z @ dirs).sort(0).values)
                return torch.stack(values)
            with np.load(folder/f'{b}.npz') as cache:
                za = projections(torch.from_numpy(cache['wa']).to(device), src)
                zb = projections(torch.from_numpy(cache['wb']).to(device), x)
            da,db = [(z-cube).abs().mean((1,2)).tolist() for z in (za,zb)]
            for i,z in enumerate(za):
                for k,dist in enumerate((zb-z).abs().mean((1,2)).tolist()):
                    writer.writerow([b,c,i/10,k/10,dist,da[i],db[k]])
    rows = np.genfromtxt(folder/'latent.csv',names=True,delimiter=',')
    v = rows['latent_sw1'].reshape(-1,11,11)
    print('Mean latent SW1, endpoints',v.mean(0)[::10,::10])
    for key in ('cube_a','cube_b'):
        print(key,rows[key].reshape(-1,11,11).mean(0)[::10,::10])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results/joint'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    diagnose(args.out,args.device)
