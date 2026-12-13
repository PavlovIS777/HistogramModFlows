"""Paired DIV2K teacher pilot. Each batch size branches from the same 25k model."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from bench import Flows, transport
from rf_core import load_images, optimizer, train_step, evaluate, flatten


def atomic_save(obj,path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def pilot(a):
    dev = a.device
    path = a.out
    path.mkdir(exist_ok=True,parents=True)
    ids = list(range(1,9))
    with zipfile.ZipFile(a.archive) as z:
        x = load_images(z,ids,dev)
    meta = dict(ids=ids, seed=a.seed, width=1024, milestones=a.marks, fork=a.marks[-2],
                train_zip=[int(i) for i in x.shape], pytorch=str(torch.__version__),
                device=torch.cuda.get_device_name() if dev=='cuda' else 'cpu')
    manifest = path/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=meta:
        raise ValueError('Inconsistent settings. Use a new --out')
    manifest.write_text(json.dumps(meta,indent=2))
    def clock():
        if dev=='cuda':
            torch.cuda.synchronize()
        return time.perf_counter()

    for batch in a.batch:
        torch.manual_seed(a.seed)
        model = Flows(len(ids),1024,dev)
        prefix = path/f'b{batch}'
        prefix.mkdir(exist_ok=True)
        def run(name, start, stops, prior, target=None, cost=0.):
            opt = optimizer(model)
            elapsed = prior+cost
            step = start
            for stop in stops:
                tick = clock()
                for _ in range(stop-step):
                    loss = train_step(model,opt,x,batch,target)
                elapsed += clock()-tick
                step = stop
                metrics = evaluate(model,x)
                if not all(np.isfinite(v).all() for v in metrics.values()):
                    raise FloatingPointError('Nonfinite flows')
                info = dict(batch=batch,mode=name,steps=step,seconds=elapsed,pair_seconds=cost,
                            last_loss=loss.item(),**metrics)
                atomic_save(dict(params=flatten(model).cpu(),**info),prefix/f'{name}_{step}.pt')
                (prefix/f'{name}_{step}.json').write_text(json.dumps(info,indent=2))
                print(batch,name,step,round(elapsed,2),
                      {k:round(np.mean(v).item(),5) for k,v in metrics.items()},flush=True)
            return elapsed

        fork, end = a.marks[-2:]
        split = prefix/'fork.pt'
        if not split.exists():
            elapsed = run('rf',0,a.marks[:-1],0.)
            atomic_save(dict(model=model.state_dict(),elapsed=elapsed),split)
        for name in ('rf','reflow'):
            if (prefix/f'{name}_{end}.json').exists():
                continue
            ck = torch.load(split,map_location=dev,weights_only=True)
            model.load_state_dict(ck['model'])
            torch.manual_seed(a.seed+1)
            tick = clock()
            target = transport(model,x,100) if name=='reflow' else None
            cost = clock()-tick if target is not None else 0.
            run(name,fork,[end],ck['elapsed'],target,cost)
            del target


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('data/train.zip'))
    p.add_argument('--out',type=Path,default=Path('results/pilot'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',nargs='+',type=int,default=[512,2048,8192])
    p.add_argument('--marks',nargs='+',type=int,default=[1000,5000,10000,25000,50000])
    p.add_argument('--seed',type=int,default=42)
    a = p.parse_args()
    if len(a.marks)<2 or sorted(set(a.marks))!=a.marks or min(a.marks+a.batch)<=0:
        p.error('Positive batch sizes and increasing checkpoints required')
    pilot(a)
