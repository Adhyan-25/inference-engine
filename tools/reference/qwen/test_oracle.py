"""Controls for the offline reference. No model download or engine build required."""

import io
import unittest

from freeze import ranking
from oracle import Source, attention, half, linear, rotation
import numpy as np


class OracleTests(unittest.TestCase):
    def test_source_identity(self):
        with self.assertRaisesRegex(ValueError, "wrong checkpoint"):
            Source(io.BytesIO(b"changed"), stored=False)

    def test_order_and_half_rounding(self):
        x = np.array([[1e10, 1, -1e10, 2]], "<f4")
        self.assertEqual(linear(x, np.ones((1, 4), "<f4")).item(), 2)
        ties = np.array([1 + 2**-11, 1 + 3*2**-11], "<f4")
        self.assertEqual(half(ties).tolist(), [1, 1 + 2**-9])

    def test_split_rotation(self):
        x = np.zeros((2, 64), "<f4")
        x[:, 0] = 1
        x[:, 32] = 3
        y = rotation([0, 1])(x)
        np.testing.assert_array_equal(y[0], x[0])
        np.testing.assert_allclose(y[1, [0, 32]], [-1.984111, 2.462378], atol=1e-6)

    def test_disjoint_prefixes_and_seven_heads_per_group(self):
        q = np.zeros((4, 896), "<f4")
        k = np.zeros((4, 128), "<f4")
        v = np.zeros_like(k)
        v[:, 0] = [1, 3, 9, 5]
        v[:, 64] = [2, 6, 18, 10]
        result = attention(q, k, v, [0, 1, 0, 1])
        for head in range(14):
            expected = [1, 2, 9, 7] if head < 7 else [2, 4, 18, 14]
            self.assertEqual(result[:, head * 64].tolist(), expected)

    def test_tie_and_valid_ids(self):
        scores = np.zeros(151936, "<f4")
        scores[151643:] = 3
        scores[151643] = scores[151645] = 2
        result = ranking(scores)
        self.assertEqual((result["top"], result["second"], result["margin"]), (151643, 151645, 0))


if __name__ == "__main__":
    unittest.main()
