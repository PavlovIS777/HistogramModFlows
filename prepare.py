"""Fetch only the published B6 weights and DIV2K validation images."""
import hashlib
from pathlib import Path
import shutil
import urllib.request

WEIGHTS = '78ed4c2cee34424980ec9da25b0cc0281f9cc47702ea9507f8a36c22024540d0'
VALID = '20dd31fd84d777bc1cf5d6b7654a3f569c0aec74458ae094122ad1d0489900fc'


def check(path, expected):
    with path.open('rb') as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            sha.update(chunk)
        digest = sha.hexdigest()
    if digest != expected:
        raise ValueError(f'Checksum failed for {path}: {digest}')


def fetch(name, url, expected):
    path = Path('data') / name
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        check(path, expected)
    else:
        tmp = path.with_suffix('.partial')
        with urllib.request.urlopen(url, timeout=120) as src, tmp.open('wb') as dest:
            shutil.copyfileobj(src, dest)
        check(tmp, expected)
        tmp.replace(path)
    print('Verified', path)


if __name__ == '__main__':
    fetch('b6.pt', 'https://huggingface.co/MariaLarchenko/modflows_color_encoder/resolve/f7b7077946ed02d70a410a58b780cdc3b3883635/modflows_color_encoder_B6_dim_8195_iter_751001.pt', WEIGHTS)
    fetch('valid.zip', 'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip', VALID)
