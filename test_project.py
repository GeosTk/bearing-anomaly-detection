"""Run with python -m unittest. No network required."""
import unittest

import numpy as np
import pandas as pd

from src.evaluate import RESULTS, evaluate
from src.feature_extraction import extract
from src.preprocessing import FS, N


class ProjectTests(unittest.TestCase):
    def test_sinusoid(self):
        x = np.sin(2*np.pi*2000*np.arange(N)/FS)
        row = extract(x[None, :]).iloc[0]
        self.assertAlmostEqual(row.rms, np.sqrt(.5))
        self.assertAlmostEqual(row.dominant_hz, 2000)
        self.assertAlmostEqual(row.power_mid, .5)
        self.assertAlmostEqual(row.power_high + row.power_low, 0)

    def test_constant(self):
        with self.assertRaises(ValueError):
            extract(np.ones((1, N)))

    def test_predictions(self):
        pred = pd.read_csv(RESULTS / "predictions.csv")
        self.assertEqual(len(pred), 1280)
        self.assertFalse(pred.duplicated(["model", "id", "window"]).any())
        self.assertTrue(pred.alarm.eq(pred.score > 0).all())
        self.assertTrue(pred.groupby(["model", "hp", "condition"]).size().eq(40).all())
        _, summary = evaluate(pred)
        expected = pd.read_csv(RESULTS / "model_comparison.csv", index_col="model")
        pd.testing.assert_frame_equal(summary, expected, atol=1e-10)
