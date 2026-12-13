import unittest
import numpy as np
from PIL import Image
import torch

from permutation import shuffle, tensor, encode_input, sw1, probes
from vendor.modflows.encoder import enc_preprocess
from vendor.modflows.neural_ode import NeuralODE


class Permutations(unittest.TestCase):
    def test_exact_rgb_multiset(self):
        gen = np.random.default_rng(42)
        rgb = gen.integers(0, 256, (200, 3))
        order = gen.permutation(len(rgb))
        for fraction in (0, .1, .5, 1):
            y = shuffle(rgb, order, fraction, gen)
            np.testing.assert_array_equal(y[order[int(fraction*len(rgb)):]],
                                          rgb[order[int(fraction*len(rgb)):]])
            self.assertCountEqual(map(tuple, y), map(tuple, rgb))

    def test_layout(self):
        im = Image.fromarray(np.random.default_rng(7).integers(0,256,(71,93,3),dtype=np.uint8))
        x = encode_input(im)
        self.assertTrue(torch.equal(tensor(x,'cpu')[0],enc_preprocess(im)))
        expected = np.asarray(enc_preprocess(im,image=True),dtype=np.float32)/255
        np.testing.assert_array_equal(x,expected.reshape(-1,3))

    def test_probes(self):
        f = NeuralODE(3, 'cpu', hidden=12)
        x = torch.rand(32,3)
        q,t = probes(f,x)
        final = q[-32:]+f(q[-32:],t[-32:])/8
        torch.testing.assert_close(final,f.sample(x,N=8))
        d = torch.eye(3)
        self.assertEqual(sw1(x.flip(0),x.sort(0).values,d).item(),0)
