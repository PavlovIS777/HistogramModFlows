"""Restartable batched training and export of individual DIV2K teachers."""
import argparse
import csv
import hashlib
import json
import math
import time
import zipfile
from pathlib import Path

import torch

import rf_core as rf
from bench import Flows, transport


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=Path('data/train.zip'))
    p.add_argument('--out', type=Path, default=Path('results/teachers'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--count', type=int, required=True, help='Use 800 for the complete training set')
    p.add_argument('--restart-at', type=int, default=0,
                   help='Reset Adam at this step for a matched RF-only control')
    for key, default in dict(first=1, group=8, batch=512, steps=50000, reflow=0,
                             every=1000, seed=42).items():
        p.add_argument('--'+key, type=int, default=default)
    a = p.parse_args(argv)
    if min(a.first, a.count, a.group, a.batch, a.steps, a.every) < 1 or a.reflow < 0:
        p.error('Positive sizes and a nonnegative Reflow length are required')
    if a.first + a.count > 801:
        p.error('Training IDs are 1 to 800 inclusive')
    if not 0 <= a.restart_at < a.steps or (a.restart_at and a.reflow):
        p.error('Use --restart-at only inside an RF-only run')
    return a


def atomic(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    if path.suffix == '.json':
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    else:
        torch.save(value, tmp)
    tmp.replace(path)


def histograms(x):
    result = {}
    for bins in (8, 16, 32):
        r, g, b = (x*bins).long().clamp(0, bins-1).unbind(-1)
        idx = (r*bins+g)*bins+b
        result[bins] = torch.bincount(idx, minlength=bins**3).float()/len(x)
    return result


def group_train(a, x, ids, checkpoint, report):
    cuda = x.is_cuda
    pair_file = checkpoint.with_suffix('.pairs.pt')
    seed = a.seed + 2*(ids[0]-1)
    torch.manual_seed(seed)
    model = Flows(len(ids), 1024, x.device)
    opt = rf.optimizer(model)
    step, target = 0, None
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['ids'] != ids:
            raise ValueError('Checkpoint group mismatch')
        step = state['step']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        if state['paired']:
            target = torch.load(pair_file, weights_only=True, map_location=x.device)
        torch.set_rng_state(state['rng'])
        if cuda:
            torch.cuda.set_rng_state(state['cuda_rng'])
    total = a.steps + a.reflow
    while step < total:
        paired = step >= a.steps
        if a.restart_at and step == a.restart_at:
            torch.manual_seed(seed+1)
            opt = rf.optimizer(model)
        if paired and target is None:
            torch.manual_seed(seed+1)
            target = transport(model, x, 100)
            # One immutable copy per active group, not a 26 MB write every save.
            atomic(pair_file, target)
            opt = rf.optimizer(model)
        stop = min(step + a.every, total if paired else a.steps)
        if step < a.restart_at:
            stop = min(stop, a.restart_at)
        for _ in range(stop-step):
            loss = rf.train_step(model, opt, x, a.batch, target)
        step = stop
        value = float(loss)
        if not math.isfinite(value):
            raise ValueError(f'Nonfinite loss at step {step}, group {ids}')
        atomic(checkpoint, dict(ids=ids, step=step, model=model.state_dict(),
                                optimizer=opt.state_dict(), paired=paired,
                                rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state() if cuda else None))
        report(step, 'reflow' if paired else 'rf', value)

    metrics = rf.evaluate(model, x)
    weights = rf.flatten(model).detach().cpu()
    if weights.shape != (len(ids), 8195) or not torch.isfinite(weights).all():
        raise ValueError('Invalid teacher weights')
    rows = []
    for i, number in enumerate(ids):
        row = dict(image_id=number, **{key: float(metrics[key][i])
                                    for key in ('cube_sw1','cycle_rmse','outside')})
        if not all(map(math.isfinite, row.values())):
            raise ValueError(f'Nonfinite evaluation for {number}')
        atomic(a.out/f'{number:04d}.pt', dict(metrics=row, theta=weights[i].clone(),
                                              hist=histograms(x[i].cpu())))
        rows.append(row)
    return rows


def train(a):
    a.out.mkdir(exist_ok=True, parents=True)
    total = a.steps+a.reflow
    groups = [list(range(first, min(first+a.group, a.first+a.count)))
              for first in range(a.first, a.first+a.count, a.group)]
    completed = []
    started = time.monotonic()
    initial = None

    def report(step, stage, loss):
        progress = len(completed)*total + len(ids)*step
        elapsed = time.monotonic()-started
        remaining = total*a.count-progress
        eta = round(elapsed*remaining/(progress-initial)) if progress > initial else None
        status = dict(completed=len(completed), count=a.count, group=ids, stage=stage,
                      updates=step, updates_per_teacher=total, loss=loss, eta_seconds=eta,
                      session_seconds=round(elapsed, 2), timestamp=time.time())
        atomic(a.out/'status.json',status)
        print(json.dumps(status), flush=True)

    with zipfile.ZipFile(a.archive) as z:
        entries = [(p.filename,p.CRC,p.file_size) for p in z.infolist()]
        manifest = {k:v for k,v in vars(a).items() if k not in ('archive','out','every')}
        manifest.update(zip_id=hashlib.sha256(repr(entries).encode()).hexdigest(),
                        torch=str(torch.__version__), width=1024, lr=0.0005, format=2)
        path = a.out/'config.json'
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('Resume configuration differs. Select a new --out.')
        else:
            if any(a.out.iterdir()):
                raise ValueError('New run requires an empty --out.')
            atomic(path,manifest)

        for ids in groups:
            key = f'{ids[0]:04d}'
            marker = a.out/f'group_{key}.json'
            ckpt = a.out/f'active_{key}.ckpt'
            if marker.exists() and all((a.out/f'{i:04d}.pt').is_file() for i in ids):
                completed.extend(json.loads(marker.read_text()))
                continue
            if initial is None:
                saved = torch.load(ckpt,map_location='cpu',weights_only=True)['step'] if ckpt.exists() else 0
                initial = len(completed)*total+len(ids)*saved
            x = rf.load_images(z, ids, a.device)
            rows = group_train(a, x, ids, ckpt, report)
            atomic(marker,rows)
            completed.extend(rows)
            ckpt.unlink(missing_ok=True)
            ckpt.with_suffix('.pairs.pt').unlink(missing_ok=True)
            write_csv(a.out,completed)
            report(0,'exported',None)
        write_csv(a.out,completed)
        initial = 0
        report(0,'complete',None)


def write_csv(folder, rows):
    tmp = folder/'metrics.csv.tmp'
    with tmp.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(folder/'metrics.csv')


if __name__ == '__main__':
    train(arguments())
