import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import zipfile

from PIL import Image
import torch

import a100
import pack_rf
from vendor.modflows.neural_ode import NeuralODE


class Pipeline(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_external(self):
        im = self.root / "data/merged/cat"
        wt = self.root / "check_points/latent_flow_merged_8195/cat"
        im.mkdir(parents=True)
        wt.mkdir(parents=True)
        Image.new("RGB", (21, 12), (30, 24, 17)).save(im / "one.png")
        net = NeuralODE(3, "cpu", hidden=1024)
        torch.save(net.state_dict(), wt / "one_model")
        with patch.object(pack_rf, "N_AUTHORS", 1):
            csv = pack_rf.upstream_manifest(self.root)
        archive = self.root / "data.zip"
        pack_rf.write_pack(
            archive,
            pack_rf.paired(csv, 1),
            "external-pairs",
            pack_rf.sha(csv.read_bytes()),
        )
        args = SimpleNamespace(
            archive=archive, mode="paired", smoke=False, count=None, device="cpu"
        )
        out = self.root / "rf"
        with zipfile.ZipFile(archive) as z, self.assertRaises(ValueError):
            a100.verify_pack(z, "reproduce")
        with self.assertRaises(ValueError):
            a100.teachers(args, out)
        with (
            patch.object(a100, "N_AUTHORS", 1),
            patch.object(a100, "fit_one", side_effect=AssertionError),
        ):
            a100.teachers(args, out)
            a100.teachers(args, out)
        self.assertEqual(
            (out / "state_dict/0001.pt").read_bytes(), (wt / "one_model").read_bytes()
        )
        item = torch.load(out / "0001.pt", weights_only=True)
        self.assertTrue(torch.equal(item["theta"], a100.flatten(net)))
        (wt / "one_model").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            list(pack_rf.paired(csv, 1))

    def test_resume_boundary(self):
        cfg = dict(seed=42, steps=2, batch=10)
        x = torch.rand(24, 3)
        ref = a100.flatten(a100.fit_one(x, 1, self.root, cfg))
        step = a100.update
        temp = self.root / "restart"
        temp.mkdir()

        def stop(*args):
            if args[-1]:
                raise KeyboardInterrupt
            return step(*args)

        with (
            patch.object(a100, "update", side_effect=stop),
            self.assertRaises(KeyboardInterrupt),
        ):
            a100.fit_one(x, 1, temp, cfg)
        resumed = a100.flatten(a100.fit_one(x, 1, temp, cfg))
        self.assertTrue(torch.equal(ref, resumed))
