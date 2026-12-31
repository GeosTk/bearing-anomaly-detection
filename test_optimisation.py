import unittest

import numpy as np
import pandas as pd

from src.optimise import OUT, RESULTS, split
from src.threshold_optimisation import midpoint, robust_z


class OptimisationTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(midpoint([1, 2], [4, 5]), 3)
        self.assertLess(midpoint([1, 4], [3, 5]), 3)
        self.assertAlmostEqual(robust_z(np.array([1, 2, 3]), 3), 1/1.4826)
        with self.assertRaises(ValueError):
            robust_z(np.ones(5), 1)

    def test_original_predictions_and_splits(self):
        scores = pd.read_csv(OUT / "scores.csv")
        baseline = pd.read_csv(RESULTS / "predictions.csv")
        pd.testing.assert_frame_equal(scores.iloc[:len(baseline)][baseline.columns], baseline)
        table = pd.read_csv(OUT / "features.csv")
        for hp in range(4):
            dev, test = split(table, hp)
            self.assertTrue(set(dev.id).isdisjoint(test.id))
            self.assertEqual(len(dev), 480)
            ref = dev[dev.condition == "Healthy"].rms
            expected = robust_z(ref, test.rms) > 8
            actual = scores[(scores.model == "MAD 8") & (scores.hp == hp) & (scores.mil <= 7)]
            np.testing.assert_array_equal(expected, actual.alarm)
        self.assertTrue(scores.alarm.eq(scores.score > 0).all())
        self.assertTrue(scores[scores.mil > 7].groupby("model").size().eq(880).all())

    def test_local_calibration(self):
        table = pd.read_csv(OUT / "features.csv")
        local = pd.read_csv(OUT / "known_scores.csv")
        self.assertTrue(local.window.ge(20).all())
        for hp in range(4):
            data = table[table.hp == hp]
            ref = data[(data.condition == "Healthy") & (data.window < 16)]
            test = data[data.window >= 20]
            self.assertEqual(len(ref), 16)
            expected = robust_z(ref.rms, test.rms)-5
            actual = local[(local.model == "Local MAD 5") & (local.hp == hp)]
            np.testing.assert_allclose(expected, actual.score, atol=1e-9)

    def test_hybrids(self):
        scores = pd.read_csv(OUT / "scores.csv")
        flags = scores.pivot(index=["id", "window"], columns="model", values="alarm")
        self.assertTrue((flags["AND"] == (flags.IF & flags["RMS midpoint"])).all())
        self.assertTrue((flags["OR"] == (flags.IF | flags["RMS midpoint"])).all())
