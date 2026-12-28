"""Regression checks for single-query paged attention."""
import unittest

import numpy as np

from paged_kv import DIM, LENGTHS, compare, dense, paged


class TestPagedAttention(unittest.TestCase):
    def test_capacity_accounting(self):
        for block, pages, unused in [(8,8623,403), (16,4338,827),
                                     (32,2204,1947), (64,1138,4251)]:
            with self.subTest(block=block):
                actual, slack, err = compare(LENGTHS, block)
                self.assertEqual((actual, slack), (pages, unused))
                self.assertLess(err, 1e-12)

    def test_tail_boundaries(self):
        for b in [8,16,32,64]:
            count, slack, _ = compare([1,b-1,b,b+1,2*b], b)
            self.assertEqual(count,7)
            self.assertEqual(slack,2*b-1)

    def test_late_maximum(self):
        # A new maximum on the final page must rescale prior contributions.
        q = np.ones(DIM)
        k = np.array([np.full(DIM, v) for v in [100., 99., 100.25]])
        v = np.arange(3 * DIM).reshape(3, DIM)
        pool = np.full((2,2,2,DIM), np.nan)
        pool[1] = [k[:2], v[:2]]
        pool[0,:,0] = [k[2], v[2]]
        got = paged(q, pool, [1,0], 3)
        np.testing.assert_allclose(got, dense(q,k,v), atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
