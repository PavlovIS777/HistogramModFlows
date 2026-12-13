"""Build the offline contact sheet of all final teacher transfers."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from vendor.modflows.neural_ode import NeuralODE


@torch.inference_mode()
def build(folder, archive, device):
    cfg = json.loads((folder/'config.json').read_text())
    ids = cfg['ids']
    last = cfg['milestones'][-1]
    with (folder/'pairs.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if int(r['steps'])==last]
    configs = sorted({(int(r['batch']),r['mode']) for r in rows})
    if not configs:
        raise ValueError('Run pilot.py and pilot_report.py first')
    out = folder/'gallery'
    out.mkdir(exist_ok=True)
    photos = {}
    with zipfile.ZipFile(archive) as z:
        for index in ids:
            with z.open(f'DIV2K_train_HR/{index:04d}.png') as f:
                im = Image.open(f).convert('RGB')
                im.thumbnail((400,400))
                im.save(out/f'{index}.png')
                photos[index] = torch.tensor(np.asarray(im),device=device).float()/255
    flow = NeuralODE(3, device, hidden=1024)
    for batch, mode in configs:
        file = folder/f'b{batch}'/f'{mode}_{last}.pt'
        weights = torch.load(file, map_location=device, weights_only=True)['params']
        for index, src in photos.items():
            flow.set_weights(weights[ids.index(index)])
            z = torch.cat([flow.sample(q,N=8) for q in src.reshape(-1,3).split(16384)])
            for j, target in enumerate(ids):
                if target == index:
                    continue
                flow.set_weights(weights[j])
                y = torch.cat([flow.inv_sample(q,N=8) for q in z.split(16384)])
                rgb = y.view(src.shape).clip(0,1).mul(255).byte().cpu().numpy()
                Image.fromarray(rgb).save(out/f'{index}-{target}-{batch}-{mode}.png',compress_level=1)
        print(batch,mode,flush=True)
    template = Path(__file__).with_name('pilot_view.html').read_text(encoding='utf8')
    (out/'index.html').write_text(template.replace('/*DATA*/[]',json.dumps(rows)), encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results/pilot'))
    p.add_argument('--archive',type=Path,default=Path('data/train.zip'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    build(a.out,a.archive,a.device)
