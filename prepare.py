"""Download and verify the data for one project stage."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request

WEIGHTS = '78ed4c2cee34424980ec9da25b0cc0281f9cc47702ea9507f8a36c22024540d0'
VALID = '20dd31fd84d777bc1cf5d6b7654a3f569c0aec74458ae094122ad1d0489900fc'
TRAIN = '9d0b9c463f6e35b6c62cc6a930ee2224f670b34c1df841a57670f9acf0f6c335'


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='Fetch only the 800 DIV2K training images')
    if parser.parse_args().train:
        fetch('train.zip', 'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip', TRAIN)
        raise SystemExit(0)
    fetch('b6.pt', 'https://huggingface.co/MariaLarchenko/modflows_color_encoder/resolve/f7b7077946ed02d70a410a58b780cdc3b3883635/modflows_color_encoder_B6_dim_8195_iter_751001.pt', WEIGHTS)
    fetch('valid.zip', 'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip', VALID)
