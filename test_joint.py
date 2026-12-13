import itertools
import unittest

import numpy as np

from joint import exact, levels
from joint_report import paired


class JointTests(unittest.TestCase):
    def test_assignment(self):
        x = np.array([[0,1,1],[0,0,1],[1,1,1]])
        y = np.array([[1,0,0],[1,1,0],[0,0,0]])
        expected = min(np.linalg.norm(x-p, axis=1).mean() for p in itertools.permutations(y))
        self.assertAlmostEqual(exact(x,y),expected)
        self.assertEqual(exact(x,x[::-1]),0)

    def test_independent_reproducible_permutations(self):
        rgb = np.arange(600).reshape(200,3)
        a,b = [list(levels(rgb,42,num,0)) for num in (851,801)]
        self.assertEqual(len(a),11)
        np.testing.assert_array_equal(a[0],rgb)
        np.testing.assert_array_equal(a,list(levels(rgb,42,851,0)))
        self.assertFalse(np.array_equal(a[-1],b[-1]))
        for y in a+b:
            self.assertCountEqual(map(tuple,y),map(tuple,rgb))

    def test_paired_contrasts(self):
        i,j = np.indices((11,11))
        m = np.stack([i+j,i+j*2])
        result = paired(m,np.array([[0,1],[1,0]]))
        self.assertEqual(result['interaction']['mean'],0)
        self.assertEqual(result['both_worse_than_either'],2)
        self.assertEqual(result['both - A']['mean'],15)
