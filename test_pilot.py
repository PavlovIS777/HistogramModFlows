import torch
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import train_teachers as tt
from rf_core import flatten, evaluate
from bench import Flows
from vendor.modflows.neural_ode import NeuralODE


class PilotTests(unittest.TestCase):
    def test_exported_fields(self):
        torch.manual_seed(55)
        net = Flows(3, 1024, 'cpu')
        x, t = torch.rand(3, 16, 3), torch.rand(3, 16, 1)
        batched = net(x, t)
        field = NeuralODE(3, 'cpu', 1024)
        for i,theta in enumerate(flatten(net)):
            field.set_weights(theta)
            torch.testing.assert_close(field(x[i],t[i]),batched[i],atol=1e-6,rtol=1e-5)

    def test_evaluation_keeps_rng(self):
        x = torch.rand(2, 128, 3)
        model = Flows(2, 12, 'cpu')
        state = torch.get_rng_state()
        metrics = evaluate(model, x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(len(metrics['cube_sw1']),2)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA check')
    def test_resume_cuda(self):
        x = torch.rand(2, 256, 3, device='cuda')
        args = tt.arguments(['--count','2','--steps','6','--reflow','6','--batch','128',
                             '--device','cuda','--every','2'])
        def progress(*args):
            pass
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            args.out = path
            tt.group_train(args,x,[1,2],path/'ref.ckpt',progress)
            def read():
                return torch.load(path/'0001.pt',weights_only=True)['theta']
            expected = read()
            for when in (4,8):
                ckpt = path/f'{when}.ckpt'
                def stop(step,*rest):
                    if step == when:
                        raise KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    tt.group_train(args,x,[1,2],ckpt,stop)
                tt.group_train(args,x,[1,2],ckpt,progress)
                torch.testing.assert_close(read(),expected,rtol=1e-5,atol=1e-6)
