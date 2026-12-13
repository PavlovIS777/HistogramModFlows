import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

import train_teachers as tt
from vendor.modflows.neural_ode import NeuralODE


class TestTeachers(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,old)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.z = self.base/'archive.zip'
        with zipfile.ZipFile(self.z,'w') as archive:
            archive.writestr('metadata','test')
        self.pixels = torch.rand(3,24,3,generator=torch.Generator().manual_seed(7))
        def load(z, ids, device):
            return self.pixels[[i-1 for i in ids]]
        mocked = patch.object(tt.rf,'load_images',side_effect=load)
        self.loader = mocked.start()
        self.addCleanup(mocked.stop)

    def args(self,name,reflow=4):
        return tt.arguments(['--out',str(self.base/name),'--count','3','--group','2',
                             '--device','cpu','--archive',str(self.z),'--steps','4',
                             '--reflow',str(reflow),'--every','2','--batch','8'])

    def test_exact_restart(self):
        ref = self.args('reference')
        tt.train(ref)
        for failure in (3,7):
            a = self.args(str(failure))
            calls = 0
            step = tt.rf.train_step
            def wrapped(*args):
                nonlocal calls
                calls += 1
                if calls == failure:
                    raise KeyboardInterrupt
                return step(*args)
            with patch.object(tt.rf,'train_step',side_effect=wrapped):
                with self.assertRaises(KeyboardInterrupt):
                    tt.train(a)
            self.assertTrue((a.out/'active_0001.ckpt').exists())
            tt.train(a)
            self.assertFalse((a.out/'active_0001.ckpt').exists())
            for i in range(1,4):
                name = f'{i:04d}.pt'
                resumed = torch.load(a.out/name,weights_only=True)
                expected = torch.load(ref.out/name,weights_only=True)
                torch.testing.assert_close(resumed,expected,rtol=0,atol=0)
            self.assertEqual(len((a.out/'metrics.csv').read_text().splitlines()),4)
            self.assertEqual(json.loads((a.out/'status.json').read_text())['completed'],3)
            self.loader.reset_mock()
            tt.train(a)
            self.loader.assert_not_called()
            a.steps += 1
            with self.assertRaisesRegex(ValueError,'configuration'):
                tt.train(a)

    def test_ordinary_export(self):
        a = self.args('plain',0)
        tt.train(a)
        item = torch.load(a.out/'0001.pt',weights_only=True)
        for b in (8,16,32):
            h = item['hist'][b]
            self.assertEqual(h.shape, (b**3,))
            self.assertAlmostEqual(float(h.sum()),1,places=6)
        model = NeuralODE(3,'cpu',hidden=1024)
        model.set_weights(item['theta'])
        x = self.pixels[:1]
        t = torch.full_like(x[..., :1],0.5)
        flow = tt.Flows(1,1024,'cpu')
        model.set_weights(tt.rf.flatten(flow)[0])
        torch.testing.assert_close(model(x[0],t[0]),flow(x,t)[0],atol=1e-6,rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
