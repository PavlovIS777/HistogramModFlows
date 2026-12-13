import tempfile
import unittest
from pathlib import Path
import json

import torch

from encoders import velocity, hist, build_encoder, load_encoder
from train_encoder import queries, arguments, fit
from train_teachers import histograms
from teacher_bank import solve, fingerprint
from vendor.modflows.neural_ode import NeuralODE


class DistillationTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def test_upstream_velocity_and_solver(self):
        flow = NeuralODE(3, "cpu", hidden=1024)
        w = torch.randn(1, 8195) * 0.02
        flow.set_weights(w[0])
        x = torch.rand(1, 64, 3)
        t = torch.rand(1, 64, 1)
        torch.testing.assert_close(
            velocity(w, x, t)[0], flow(x[0], t[0]), atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            solve(w, x, 8)[0], flow.sample(x[0], N=8), atol=1e-6, rtol=1e-5
        )

    def test_histogram_input(self):
        rgb = torch.randint(256, (2, 32, 32, 3)).float() / 255
        rgb[0, 0, 0] = 1
        for bins in (8, 16, 32):
            h = hist(rgb, bins)
            torch.testing.assert_close(histograms(rgb[0].view(-1, 3))[bins], h[0])
            model = build_encoder("hist" + str(bins))
            y = model(rgb)
            self.assertEqual(y.shape, (2, 8195))
            torch.testing.assert_close(y, model(rgb.flip(2)), rtol=0, atol=0)

    def test_conv16(self):
        rgb = torch.rand(2, 8, 8, 3)
        red = torch.tensor([[[[1.0, 0.0, 0.0]]]])
        self.assertEqual(hist(red, 16).view(16, 16, 16)[15, 0, 0], 1)
        model = build_encoder("conv16")
        theta = model(rgb)
        shuffled = rgb.flatten(1, 2)[:, torch.randperm(64)].reshape_as(rgb)
        torch.testing.assert_close(theta, model(shuffled), atol=0, rtol=0)
        field = velocity(theta, torch.rand(2, 32, 3), torch.rand(2, 32, 1))
        field.square().mean().backward()
        grad = model.net[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_matched_queries(self):
        bank = dict(
            x=torch.rand(4, 24, 3),
            z=torch.rand(4, 24, 3),
            theta=torch.randn(4, 8195) * 0.01,
        )
        first = queries(bank, 2, 16, 13, "cpu")
        torch.rand(1000)
        second = queries(bank, 2, 16, 13, "cpu")
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertFalse(torch.equal(first[2], queries(bank, 2, 16, 14, "cpu")[2]))

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            files = []
            for i in [1, 2]:
                path = d / f"{i:04d}.pt"
                torch.save(
                    dict(
                        id=i,
                        x=torch.rand(16, 3),
                        z=torch.rand(16, 3),
                        theta=torch.randn(8195) * 0.03,
                        hist={8: torch.ones(512) / 512},
                    ),
                    path,
                )
                files.append(fingerprint(path))
            (d / "manifest.json").write_text(
                json.dumps(dict(files=files, config={"count": 2}))
            )

            def run(folder, steps):
                fit(
                    arguments(
                        [
                            "hist8",
                            "--device",
                            "cpu",
                            "--batch",
                            "2",
                            "--pixels",
                            "8",
                            "--steps",
                            str(steps),
                            "--bank",
                            tmp,
                            "--out",
                            str(d / folder),
                        ]
                    )
                )

            run("full", 2)
            run("resume", 1)
            run("resume", 2)
            for name in ("full", "resume"):
                self.assertTrue((d / name / "last.ckpt").exists())
            rgb = torch.rand(2, 32, 32, 3)
            y = [
                load_encoder(d / name / "encoder.pt", "cpu")(rgb)
                for name in ("full", "resume")
            ]
            torch.testing.assert_close(*y, rtol=0, atol=0)
