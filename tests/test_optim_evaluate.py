"""Optimizer and metric tests against hand-computed expectations."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlp.evaluate import (  # noqa: E402
    accuracy,
    confusion_matrix,
    per_class_metrics,
    top_confused_pairs,
)
from mlp.optim import Adam, SGDMomentum  # noqa: E402


class TestOptimizers(unittest.TestCase):
    def test_adam_first_step_is_lr_sized(self):
        # With bias correction, step 1 moves each parameter by ~lr * sign(g).
        params = {"w": np.array([1.0, -1.0])}
        Adam(lr=0.1).step(params, {"w": np.array([0.5, -2.0])})
        np.testing.assert_allclose(params["w"], [0.9, -0.9], atol=1e-6)

    def test_adam_minimizes_quadratic(self):
        params = {"w": np.array([3.0])}
        opt = Adam(lr=0.05)
        for _ in range(300):
            opt.step(params, {"w": 2.0 * params["w"]})
        self.assertLess(abs(float(params["w"][0])), 0.05)

    def test_sgd_momentum_accelerates(self):
        params = {"w": np.array([0.0])}
        opt = SGDMomentum(lr=0.1, momentum=0.9)
        steps = []
        for _ in range(3):
            before = float(params["w"][0])
            opt.step(params, {"w": np.array([1.0])})
            steps.append(before - float(params["w"][0]))
        # Constant gradient + momentum => step size grows each iteration.
        self.assertLess(steps[0], steps[1])
        self.assertLess(steps[1], steps[2])


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.y_true = np.array([0, 0, 1, 1, 2, 2])
        self.y_pred = np.array([0, 1, 1, 1, 2, 0])
        self.cm = confusion_matrix(self.y_true, self.y_pred, num_classes=3)

    def test_confusion_matrix(self):
        np.testing.assert_array_equal(
            self.cm, np.array([[1, 1, 0], [0, 2, 0], [1, 0, 1]]))
        self.assertEqual(int(self.cm.sum()), 6)

    def test_accuracy(self):
        self.assertAlmostEqual(accuracy(self.y_true, self.y_pred), 4 / 6)

    def test_per_class_metrics(self):
        metrics = per_class_metrics(self.cm)
        # class 1: precision 2/3, recall 2/2, support 2
        self.assertAlmostEqual(metrics[1]["precision"], 2 / 3)
        self.assertAlmostEqual(metrics[1]["recall"], 1.0)
        self.assertEqual(metrics[1]["support"], 2)
        self.assertAlmostEqual(metrics[0]["f1"], 0.5)

    def test_top_confused_pairs(self):
        pairs = top_confused_pairs(self.cm, ["a", "b", "c"], k=2)
        self.assertEqual(len(pairs), 2)
        self.assertTrue(all(p["count"] == 1 for p in pairs))
        self.assertTrue(all(p["true"] != p["predicted"] for p in pairs))


if __name__ == "__main__":
    unittest.main()
