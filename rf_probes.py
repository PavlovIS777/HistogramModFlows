"""Prepare portable common probes from original DIV2K RGB before any resize."""

import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from pack_rf import div2k, sha
import io


def main():
    out = Path("data/native_probes.npz")
    with zipfile.ZipFile("data/div2k528.zip") as z:
        records = json.loads(z.read("index.json"))["rows"]
    colors = []
    hashes = []
    for i, (_, raw, _) in enumerate(div2k(Path("data/train.zip")), 1):
        digest = sha(raw)
        if digest != records[i - 1]["image_sha256"]:
            raise ValueError(f"Image mismatch {i}")
        hashes.append(digest)
        with Image.open(io.BytesIO(raw)) as im:
            pixels = np.asarray(im.convert("RGB")).reshape(-1, 3)
            idx = np.random.default_rng([137, i]).choice(
                len(pixels), 8192, replace=False
            )
            colors.append(pixels[idx])
    np.savez_compressed(out, rgb=np.stack(colors), hashes=hashes)
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
