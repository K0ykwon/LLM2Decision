"""Test the frozen decision rule without running the large models."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llm2decision import select_depth, select_npz, trends

P = Path(__file__).resolve().parents[1] / "experiments"


def inputs(d, g=None, repeat=3, n=4):
    def pair(x):
        m = np.broadcast_to(x[:, None, None], (len(x), n, n)).copy()
        m[:, np.arange(n), np.arange(n)] = 1.0
        return m

    d = np.array(d, float) / 16
    g = d if g is None else np.array(g, float) / 16
    return {
        "D": np.tile(d, (repeat + 1, 1)),
        "g": np.tile(g, (repeat + 1, 1)),
        "D_pairs": pair(d),
        "g_pairs": pair(g),
    }


class TestSelector(unittest.TestCase):
    def test_single_cut(self):
        r = select_depth(**inputs([1, 3, 4, 2, 1]))
        self.assertEqual(
            (r["left"], r["right"], r["selected"], r["disagreement"]), (3, 3, 3, None)
        )

    def test_abstain(self):
        for x in ([2, 2, 2, 2], [0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 1]):
            self.assertIsNone(select_depth(**inputs(x))["selected"])
        self.assertIsNone(select_depth(**inputs([1, 2, 3], [3, 2, 1]))["selected"])

    def test_plateau_and_earlier_noise(self):
        x = select_depth(**inputs([2, 1, 3, 4, 5, 6, 3, 1], [1, 2, 3, 4, 3, 2, 1, 0]))
        self.assertEqual(x["candidates"], [4, 5, 6])
        self.assertEqual(x["disagreement"], 5)
        self.assertEqual(x["tied_depths"], [4, 6])
        self.assertEqual(x["selected"], 4)
        self.assertEqual(x["profile"][4]["min_edge_support"], 0.0)

    def test_disconnected(self):
        r = select_depth(**inputs([1, 2, 1, 2, 1]))
        self.assertEqual(r["candidates"], [2, 4])
        self.assertFalse(r["profile"][2]["candidate"])
        self.assertEqual(r["joint"], 2)

    def test_zero_or_partial_detections(self):
        data = inputs([1, 3, 2], repeat=4)
        data["D"][1:] = 0
        self.assertIsNone(select_depth(**data)["selected"])
        data["D"][1] = data["D"][0]
        r = select_depth(**data)
        self.assertEqual(r["valid_bootstrap"], 1)
        self.assertEqual(r["selected_edge_support"], 0.25)

    def test_shape_and_nonfinite(self):
        for field, value in [
            ("g", np.zeros((3, 6))),
            ("D_pairs", np.zeros((3, 2, 2))),
            ("g_pairs", np.zeros((3, 3, 3))),
        ]:
            with self.assertRaises(ValueError):
                select_depth(**{**inputs([1, 3, 2]), field: value})
        for field in ["g", "D_pairs"]:
            x = inputs([1, 3, 2])
            x[field].flat[0] = np.nan
            with self.assertRaises(ValueError):
                select_depth(**x)
        x = inputs([1, 3, 2])
        x["D_pairs"][2, 0, 1] += 0.2
        with self.assertRaises(ValueError):
            select_depth(**x)
        x = inputs([1, 3, 2])
        x["g"][0, 2] = 0.7
        with self.assertRaises(ValueError):
            select_depth(**x)

    def test_target_field_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "bad.npz"
            np.savez(file, **inputs([1, 3, 2]), labels=[0, 1])
            with self.assertRaises(ValueError):
                select_npz(file)

    def test_enumerate_full_loss(self):
        # Exhaust all 3^7 transition strings, including ties and disjoint sets.
        v = np.array(list(itertools.product([-1, 0, 1], repeat=7)))

        def path(p):
            return np.c_[np.zeros(len(v)), np.cumsum(np.where(p, 1, -1), axis=1)] / 8

        z = trends(path(v >= 0), path(v > 0))
        expected = np.array(
            [
                [list(row[:i]).count(-1) + list(row[i:]).count(1) for i in range(8)]
                for row in v
            ]
        )
        np.testing.assert_array_equal(z["loss"], expected)
        valid = expected.min(1) < np.minimum(expected[:, 0], expected[:, -1])
        np.testing.assert_array_equal(z["valid"], valid)
        np.testing.assert_array_equal(
            z["best"], valid[:, None] & (expected == expected.min(1)[:, None])
        )

    def test_permutation_and_affine_transform(self):
        with np.load(P / "calibration" / "q30.npz") as npz:
            x = dict(npz)
        a = select_depth(**x)
        idx = [2, 0, 5, 7, 3, 4, 1, 6]
        for k, s, t in [("D", 0.5, 0.125), ("g", 0.25, 0.5)]:
            x[k] = x[k] * s + t
            m = x[k + "_pairs"][:, idx, :][:, :, idx] * s + t
            m[:, np.arange(8), np.arange(8)] = 1.0
            x[k + "_pairs"] = m
        b = select_depth(**x)
        for k in [
            "selected",
            "candidates",
            "tied_depths",
            "min_risk_depths",
            "selected_edge_support",
            "selected_risk",
        ]:
            self.assertEqual(a[k], b[k])

    def test_frozen_policies(self):
        for k, cut in [
            ("q25", 15),
            ("q15", 20),
            ("q30", 25),
            ("gem", 13),
            ("q3", 16),
            ("deepseek", 18),
        ]:
            r = select_npz(P / "calibration" / (k + ".npz"))
            self.assertEqual(r["selected"], cut)
            self.assertEqual(r["selected_risk"], 0)
            self.assertEqual(r["selected_edge_support"], 1)
            self.assertEqual([x["depth"] for x in r["profile"] if x["selected"]], [cut])
            self.assertEqual(r["tied_depths"], [cut])


if __name__ == "__main__":
    unittest.main()
