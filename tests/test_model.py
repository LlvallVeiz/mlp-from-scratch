"""Model tests, including a numerical gradient check of backpropagation."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlp.model import MLP, relu, softmax  # noqa: E402


class TestActivations(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        probs = softmax(np.array([[1.0, 2.0, 3.0], [-5.0, 0.0, 5.0]]))
        np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-12)

    def test_softmax_is_shift_invariant_and_stable(self):
        logits = np.array([[1000.0, 1001.0, 999.0]])
        probs = softmax(logits)
        self.assertTrue(np.all(np.isfinite(probs)))
        np.testing.assert_allclose(probs, softmax(logits - 1000.0), atol=1e-12)
        self.assertEqual(int(np.argmax(probs)), 1)

    def test_relu(self):
        np.testing.assert_array_equal(
            relu(np.array([-2.0, 0.0, 3.5])), np.array([0.0, 0.0, 3.5]))


class TestMLP(unittest.TestCase):
    def test_shapes_and_parameter_count(self):
        model = MLP(input_dim=784, hidden_dim=128, num_classes=10, seed=0)
        x = np.random.default_rng(0).random((7, 784))
        probs = model.predict_proba(x)
        self.assertEqual(probs.shape, (7, 10))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(7), atol=1e-10)
        self.assertEqual(model.predict(x).shape, (7,))
        # 784*128 + 128 + 128*10 + 10
        self.assertEqual(model.num_parameters, 101_770)

    def test_he_init_scale(self):
        model = MLP(input_dim=784, hidden_dim=128, num_classes=10, seed=1)
        expected = np.sqrt(2.0 / 784)
        self.assertAlmostEqual(float(model.W1.std()), expected, delta=0.15 * expected)
        np.testing.assert_array_equal(model.b1, np.zeros(128))

    def test_gradient_check(self):
        """Analytic gradients must match central finite differences."""
        rng = np.random.default_rng(3)
        model = MLP(input_dim=5, hidden_dim=4, num_classes=3, seed=3)
        x = rng.standard_normal((6, 5))
        y = np.array([0, 1, 2, 1, 0, 2])
        l2 = 0.01
        _, grads, _ = model.loss_and_grads(x, y, l2=l2)
        eps = 1e-6
        for name, param in model.params().items():
            numeric = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                original = param[idx]
                param[idx] = original + eps
                loss_plus = model.loss(x, y, l2=l2)
                param[idx] = original - eps
                loss_minus = model.loss(x, y, l2=l2)
                param[idx] = original
                numeric[idx] = (loss_plus - loss_minus) / (2 * eps)
                it.iternext()
            rel = np.linalg.norm(grads[name] - numeric) / (
                np.linalg.norm(grads[name]) + np.linalg.norm(numeric) + 1e-12)
            self.assertLess(rel, 1e-6, f"gradient mismatch for {name}: {rel:.2e}")

    def test_loss_decreases_with_gradient_steps(self):
        rng = np.random.default_rng(0)
        x = rng.random((64, 20))
        y = (x[:, 0] + x[:, 1] > 1.0).astype(int)  # learnable rule
        model = MLP(input_dim=20, hidden_dim=16, num_classes=2, seed=0)
        first = model.loss(x, y)
        for _ in range(200):
            _, grads, _ = model.loss_and_grads(x, y)
            for name, param in model.params().items():
                param -= 0.5 * grads[name]
        self.assertLess(model.loss(x, y), first * 0.5)


if __name__ == "__main__":
    unittest.main()
