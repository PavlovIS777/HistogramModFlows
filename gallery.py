"""Build an offline viewer for the exact reference permutations of repeat zero."""
import csv
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def build(folder):
    with (folder/'raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['rep']=='0' and
                (folder/(r['style']+'_shuffle10.png')).exists()]
    if not rows:
        raise ValueError('Run permutation.py with --examples first')
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    (folder/'index.html').write_text(template.replace('/*DATA*/[]',json.dumps(rows)), encoding='utf8')
    for b in sorted({r['style'] for r in rows}):
        fig, axes = plt.subplots(2,5,figsize=(14,5.6))
        for col,k in enumerate([0,1,3,5,10]):
            for ax,key in zip(axes[:,col], ['shuffle','p']):
                ax.imshow(plt.imread(folder/f'{b}_{key}{k}.png'))
                ax.axis('off')
            axes[0,col].set_title(f'{10*k}%')
        fig.suptitle(f'DIV2K {b}  /  Shuffled reference (top) and transferred colors (bottom)')
        fig.tight_layout(pad=.4)
        fig.savefig(folder/f'{b}_comparison.png',dpi=115)
        plt.close(fig)


if __name__ == '__main__':
    build(Path(sys.argv[1] if len(sys.argv)>1 else 'results/permutation'))
