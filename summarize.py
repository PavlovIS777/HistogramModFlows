"""Aggregate repeats within pairs before reporting uncertainty."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def summarize(folder):
    run = json.loads((folder/'run.json').read_text())
    rows = np.loadtxt(folder/'raw.csv', delimiter=',', skiprows=1)
    n = run['pairs']
    data = rows.reshape(n, run['repeats'], 11, 8)
    np.testing.assert_allclose(data[:, :, :, 3]*10, np.broadcast_to(np.arange(11), data.shape[:3]))
    assert len(np.unique(rows[:, :4], axis=0)) == len(rows)
    means = data.mean(axis=1)
    p = means[0,:,3]
    rng = np.random.default_rng(run['seed'])
    indices = rng.integers(n, size=(5000,n))
    fig, axes = plt.subplots(1,3, figsize=(12,3.8))
    titles = ['Velocity change (RMS L2)', 'Output change (RGB RMSE × 255)', 'Distance to style (SW1)']
    cols, keys = [p], ['alpha']
    for i, (ax, title, name) in enumerate(zip(axes,titles,['velocity','rmse255','sw1'])):
        y = means[:,:,4+i]*(255 if i==1 else 1)
        low, high = np.quantile(y[indices].mean(1), [.025,.975], axis=0)
        cols.extend([y.mean(0), low, high])
        keys.extend([name,name+'_lo',name+'_hi'])
        color = ['#2455ac','#007e72','#ac531f'][i]
        ax.fill_between(p, low, high, color=color, alpha=.16)
        ax.plot(p, y.mean(0), 'o-', color=color, lw=2, ms=4)
        ax.set(title=title, xlabel='Fraction shuffled', xlim=(-.02,1.02))
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        if i==2:
            ax.axhline(y[:,0].mean(), linestyle=':', color=color)
            d = y[:,-1]-y[:,0]
            print('Paired SW1 increase',d.mean(),np.quantile(d[indices].mean(1),[.025,.975]),sum(d>0))
        print(name, y[:,0].mean(), y[:,-1].mean())
    print('Input SW1',means[:,0,7].mean())
    fig.suptitle(f'ModFlows B6   /   {n} DIV2K pairs   /   mean and 95% pair bootstrap intervals', fontsize=13)
    fig.tight_layout(pad=1.4)
    fig.savefig(folder/'curves.png', dpi=160)
    np.savetxt(folder/'summary.csv', np.stack(cols, axis=1), delimiter=',',header=','.join(keys),comments='')
    count = min(n,run['examples'])
    if count > 0 and (folder/'801_style.png').exists():
        grid, plots = plt.subplots(count,5,figsize=(13,count*1.9+.5),squeeze=False)
        for j in range(count):
            for i, (file,label) in enumerate(zip(['content','style','p0','p5','p10'],
                                  ['Content','Original style','0% shuffled','50% shuffled','100% shuffled'])):
                ax = plots[j,i]
                if not j:
                    ax.set_title(label)
                ax.imshow(plt.imread(folder/f'{801+j}_{file}.png'))
                ax.axis('off')
        grid.tight_layout(pad=.5)
        grid.savefig(folder/'examples.jpg',dpi=130)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=Path('results/permutation'))
    summarize(parser.parse_args().folder)
