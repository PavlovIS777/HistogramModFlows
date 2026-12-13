import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import torch

from evaluate_encoders import evaluate, gray_ssim, options, ring


class Identity(torch.nn.Module):
    def forward(self, rgb):
        assert tuple(rgb.shape) == (1, 528, 528, 3)
        return rgb.new_zeros(1, 8195)


class EvaluationTests(unittest.TestCase):
    def test_splits(self):
        for split, first, size in [("dev", 801, 50), ("test", 871, 30)]:
            self.assertEqual(options(["mock.pt", "--split", split]).pairs, size)
            full = ring(split, size)
            self.assertEqual(full[-1], (first + size - 1, first))
            self.assertEqual(ring(split, 3), full[:3])
        self.assertFalse(set(sum(ring("dev", 50), ())) & set(sum(ring("test", 30), ())))

    def test_metrics_and_previews(self):
        n = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, n)
        torch.set_num_threads(1)
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            photos = out / "photos.zip"
            with zipfile.ZipFile(photos, "w") as archive:
                for idx in (801, 802, 803):
                    stream = io.BytesIO()
                    arr = rng.integers(0, 256, (48, 40, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(stream, format="PNG")
                    archive.writestr(f"DIV2K_valid_HR/{idx:04d}.png", stream.getvalue())
            args = options(
                [
                    "mock.pt",
                    "--device",
                    "cpu",
                    "--size",
                    "24",
                    "--pairs",
                    "2",
                    "--steps",
                    "1",
                    "--examples",
                    "1",
                    "--archive",
                    str(photos),
                    "--out",
                    str(out),
                ]
            )
            means = evaluate(Identity(), args)
            self.assertEqual(means["cycle_rmse"], 0)
            self.assertAlmostEqual(means["gray_ssim"], 1)
            self.assertGreater(means["style_sw1"], 0)
            self.assertEqual(means["style_sw1"], means["input_sw1"])
            self.assertGreater(means["cube_sw1"], 0)
            self.assertGreater(means["total_ms"], means["transfer_ms"])
            self.assertEqual(
                means, json.loads((out / "summary.json").read_text())["mean"]
            )
            self.assertEqual(len((out / "pairs.csv").read_text().splitlines()), 3)
            with Image.open(out / "0801_0802.png") as im:
                self.assertEqual(im.size, (72, 24))
            self.assertFalse((out / "0802_0803.png").exists())
            self.assertLess(gray_ssim(arr / 255, arr[::-1] / 255), 1)


if __name__ == "__main__":
    unittest.main()
