import unittest

import torch

from encoders import build_encoder, hist

from study_test import solve


class StudyTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def test_sampling(self):
        import numpy as np
        from PIL import Image
        from pack_rf import sample_pixels

        rgb = (
            np.arange(600**2, dtype=np.uint32)
            .view(np.uint8)
            .reshape(600, 600, 4)[:, :, :3]
        )
        im = Image.fromarray(rgb)
        a = sample_pixels(im, 1)
        self.assertTrue(np.array_equal(a, sample_pixels(im, 1)))
        self.assertEqual(len(np.unique(a, axis=0)), 528**2)
        ids = a.astype(np.int64) @ np.array([1, 256, 65536])
        self.assertLess(ids.max(), 600**2)
        self.assertFalse(np.array_equal(a, sample_pixels(im, 2)))

    @torch.no_grad()
    def test_transfer_invariance(self):
        rgb = torch.rand(2, 16, 16, 3)
        perm = rgb.flatten(1, 2)[:, torch.randperm(256)].reshape_as(rgb)
        model = build_encoder("conv16").eval()
        self.assertTrue(torch.equal(hist(rgb, 16), hist(perm, 16)))
        x = torch.rand(1, 64, 3)

        def transfer(images):
            a, b = model(images).split(1)
            return solve(b, solve(a, x), True)

        self.assertTrue(torch.equal(transfer(rgb), transfer(perm)))
