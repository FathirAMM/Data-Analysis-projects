import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import boston_data as bd


def fake_statlib(n=3):
    """n records in StatLib's two-line layout: 11 values, then 3 (with NaN padding)."""
    rows = []
    for i in range(n):
        rows.append([float(i * 100 + j) for j in range(11)])
        rows.append([float(i * 100 + 11), float(i * 100 + 12), 20.0 + i] + [np.nan] * 8)
    return pd.DataFrame(rows)


class BostonTests(unittest.TestCase):
    def test_parse_two_line_records(self):
        data, target = bd.parse_statlib(fake_statlib())
        self.assertEqual(data.shape, (3, 13))
        self.assertEqual(data[1, 0], 100.0)
        self.assertEqual(data[1, 12], 112.0)
        self.assertEqual(target.tolist(), [20.0, 21.0, 22.0])

    def test_cache_gives_sklearn_style_object(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "boston.csv"
            data, target = bd.parse_statlib(fake_statlib())
            df = pd.DataFrame(data, columns=bd.FEATURES)
            df["MEDV"] = target
            df.to_csv(cache, index=False)
            b = bd.load_boston(cache=cache, url="http://invalid.example/never-used")
            self.assertEqual(b.data.shape, (3, 13))
            self.assertEqual(list(b.feature_names), bd.FEATURES)
            self.assertEqual(b["target"].tolist(), [20.0, 21.0, 22.0])
            self.assertIn("DESCR", b.keys())
            with self.assertRaises(AttributeError):
                b.nope


if __name__ == "__main__":
    unittest.main()
