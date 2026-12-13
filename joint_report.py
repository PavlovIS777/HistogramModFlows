"""Summarize paired interventions and generate the static two-slider viewer."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def paired(values, draws):
    a, b, both = values[:,10,0], values[:,0,10], values[:,10,10]
    base = values[:,0,0]
    changes = {'A - base': a-base, 'B - base': b-base, 'both - base': both-base,
               'both - A': both-a, 'both - B': both-b, 'interaction': both-a-b+base}
    out = {}
    for key, delta in changes.items():
        low, high = np.quantile(delta[draws].mean(1),[.025,.975])
        out[key] = dict(mean=float(delta.mean()), lo=float(low), hi=float(high),
                        positive_pairs=int((delta>0).sum()))
    out['both_worse_than_either'] = int((both>np.maximum(a,b)).sum())
    return out


def summarize(folder):
    run = json.loads((folder/'run.json').read_text())
    n, reps = run['pairs'], run['repeats']
    values = np.genfromtxt(folder/'raw.csv', names=True, delimiter=',')
    arr = values.reshape(n,reps,11,11)
    flat = np.indices(arr.shape)
    for name, grid in zip(['style','content','rep','a','b'],
                          [801+flat[0],851+flat[0],flat[1],flat[2]/10,flat[3]/10]):
        np.testing.assert_array_equal(arr[name],grid)
    for key in ('velocity_a','velocity_b','cube_sw1','sw1','rmse255'):
        if not np.isfinite(arr[key]).all():
            raise ValueError(f'Bad measurements: {key}')
    assert (arr['rmse255'][:,:,0,0]==0).all()
    assert (arr['velocity_a'][:,:,0,:]==0).all() and (arr['velocity_b'][:,:,:,0]==0).all()
    assert not np.ptp(arr['cube_sw1'],axis=-1).any()
    assert np.isfinite(arr['w1'][:,:,::10,::10]).all()
    rng = np.random.default_rng(run['seed'])
    draws = rng.integers(n,size=(5000,n))
    keys = list(values.dtype.names[5:])
    per_pair = {k:arr[k].mean(1) for k in keys}
    avg = {k:v.mean(0) for k,v in per_pair.items()}
    with (folder/'summary.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['a','b',*keys])
        for i,k in np.ndindex(11,11):
            writer.writerow([i/10,k/10,*[m[i,k] if np.isfinite(m[i,k]) else '' for m in avg.values()]])
    contrasts = {name:paired(per_pair[name],draws) for name in ('sw1','w1','rmse255')}
    (folder/'contrasts.json').write_text(json.dumps(contrasts,indent=2))
    print(contrasts['sw1'])
    fig,ax = plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for axis, key, title, cmap in zip(ax[:2],['sw1','rmse255'],
            ['Palette error · SW1','Output change · RGB RMSE (0–255)'],['viridis','magma']):
        m = avg[key]
        img = axis.imshow(m,origin='lower',cmap=cmap)
        axis.set(xlabel='Style shuffled (%)',ylabel='Content shuffled (%)',title=title)
        axis.set_xticks(range(0,11,2),range(0,101,20))
        axis.set_yticks(range(0,11,2),range(0,101,20))
        for i,k in [(0,0),(0,10),(10,0),(10,10)]:
            axis.text(k,i,format(m[i,k],'.3f' if key=='sw1' else '.1f'),color='white',
                      ha='center',va='center',fontsize=8,bbox=dict(facecolor='#101b29',edgecolor='none',pad=2))
        fig.colorbar(img,ax=axis,shrink=.75)
    for label, y, color in [('Content only',per_pair['sw1'][:,:,0],'#254b9c'),
                             ('Style only',per_pair['sw1'][:,0,:],'#ca6316'),
                             ('Both',per_pair['sw1'].diagonal(axis1=1,axis2=2),'#067764')]:
        low, high = np.quantile(y[draws].mean(1),[.025,.975],axis=0)
        x = np.arange(11)*10
        ax[2].plot(x,y.mean(0),'o-',label=label,color=color,ms=4)
        ax[2].fill_between(x,low,high,color=color,alpha=.11)
    ax[2].set(xlabel='Selected pixels (%)',ylabel='SW1', title='Mean palette error · 95% intervals')
    ax[2].grid(alpha=.16)
    ax[2].legend(frameon=False)
    fig.suptitle(f'ModFlows B6  /  {n} DIV2K pairs  ×  {reps} repeats',fontsize=15)
    fig.savefig(folder/'grid.png',dpi=155)
    plt.close(fig)


def viewer(folder):
    with (folder/'raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['rep']=='0' and
                (folder/r['style']/'10-10.png').exists()]
    if not rows:
        raise ValueError('Generate at least one full preview grid first')
    for r in rows:
        i,k = [round(float(r[name])*10) for name in ('a','b')]
        for name in ('content', 'a0','b0', f'a{i}', f'b{k}', f'{i}-{k}'):
            if not (folder/r['style']/(name+'.png')).is_file():
                raise FileNotFoundError((r['style'],name))
    template = Path(__file__).with_name('joint.html').read_text(encoding='utf8')
    (folder/'index.html').write_text(template.replace('/*DATA*/[]',json.dumps(rows)),encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path,nargs='?',default=Path('results/joint'))
    p.add_argument('--metrics-only',action='store_true')
    a = p.parse_args()
    summarize(a.folder)
    if not a.metrics_only:
        viewer(a.folder)
