import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import torch

import fast_rf as rf
from bench import Flows
from a100 import NeuralODE, flatten


class TestFast(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        torch.manual_seed(180)
        self.x = torch.rand(3, 36, 3)
        self.cfg = dict(
            seed=42, count=3, lr=5e-4, batch=12, steps=6, bf16=False, graph=False
        )

    def test_paired(self):
        a, b = rf.draw(self.x, self.x + 1, 20, True)
        self.assertTrue(torch.equal(a + 1, b))
        self.assertEqual(len(torch.unique(a[0], dim=0)), 20)

    def test_independent_adam(self):
        for size in (1, 3):
            # Compare the algebra in double precision. Tiny GEMM rounding
            # differences near zero can change the first Adam update in FP32.
            x = self.x[:size].double()
            z = torch.rand_like(x)
            model = Flows(size, 1024, "cpu").double()
            refs = [NeuralODE(3, "cpu", hidden=1024).double() for _ in range(size)]
            for ref, w in zip(refs, rf.flatten(model)):
                ref.set_weights(w)
            opts = [torch.optim.Adam(m.parameters(), lr=5e-4) for m in refs]
            runner = rf.Runner(model, x, z, self.cfg, False)
            for _ in range(3):
                state = torch.get_rng_state()
                runner.step()
                torch.set_rng_state(state)
                a, b = rf.draw(x, z, 12, False)
                t = torch.rand_like(a[..., :1])
                q = t * b + (1 - t) * a
                for i, (net, opt) in enumerate(zip(refs, opts)):
                    opt.zero_grad()
                    ((b[i] - a[i]) - net(q[i], t[i])).square().mean().backward()
                    opt.step()
            torch.testing.assert_close(
                rf.flatten(model),
                torch.stack([flatten(m) for m in refs]),
                atol=1e-10,
                rtol=1e-9,
            )

    def test_restart(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            args = self.x, [1, 2, 3], folder, self.cfg
            reference = rf.fit(*args)
            (folder / "group_0001.ckpt").unlink()
            save = rf.atomic

            def stop(path, value):
                save(path, value)
                if path.suffix == ".ckpt":
                    raise KeyboardInterrupt

            with (
                patch.object(rf, "atomic", side_effect=stop),
                self.assertRaises(KeyboardInterrupt),
            ):
                rf.fit(*args)
            self.assertTrue(torch.equal(reference, rf.fit(*args)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            x = self.x.cuda()
            model = Flows(3, 1024, "cuda")
            runner = rf.Runner(
                model, x, torch.rand_like(x), dict(self.cfg, graph=True), False
            )
            for _ in range(6):
                runner.step()
            before = model.w.detach().clone()
            runner.step()
            self.assertFalse(torch.equal(before, model.w))
            self.assertEqual(runner.opt.state[model.w]["step"].item(), 7)
