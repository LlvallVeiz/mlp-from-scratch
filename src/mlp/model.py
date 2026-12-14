"""A one-hidden-layer MLP (784 -> 128 ReLU -> 10 softmax) in pure NumPy.

Forward pass, softmax cross-entropy loss, and backpropagation are all
derived and implemented by hand — no autograd, no ML framework.
"""

from __future__ import annotations

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax, numerically stabilised by subtracting the row max."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class MLP:
    """Multilayer perceptron with one ReLU hidden layer and softmax output.

    Weights use He initialization (He et al., 2015): ``W ~ N(0, 2/fan_in)``,
    which keeps activation variance roughly constant through ReLU layers.
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 128,
        num_classes: int = 10,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.W1 = (rng.standard_normal((input_dim, hidden_dim))
                   * np.sqrt(2.0 / input_dim)).astype(np.float64)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = (rng.standard_normal((hidden_dim, num_classes))
                   * np.sqrt(2.0 / hidden_dim)).astype(np.float64)
        self.b2 = np.zeros(num_classes, dtype=np.float64)

    # -- parameter access (used by optimizers and gradient checking) -----
    def params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    @property
    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params().values()))

    # -- forward -----------------------------------------------------------
    def _forward(self, x: np.ndarray):
        """Return (probabilities, cache) where cache feeds backpropagation."""
        z1 = x @ self.W1 + self.b1          # (n, hidden)
        a1 = relu(z1)                        # (n, hidden)
        logits = a1 @ self.W2 + self.b2      # (n, classes)
        probs = softmax(logits)
        return probs, (x, z1, a1, logits)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probs, _ = self._forward(np.asarray(x, dtype=np.float64))
        return probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    # -- loss + gradients ----------------------------------------------------
    def loss(self, x: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
        """Mean softmax cross-entropy (+ optional L2 on weights only)."""
        x = np.asarray(x, dtype=np.float64)
        _, (_, _, _, logits) = self._forward(x)
        # Stable log-softmax via the log-sum-exp trick.
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        n = len(x)
        ce = -float(log_probs[np.arange(n), y].mean())
        if l2:
            ce += 0.5 * l2 * float((self.W1 ** 2).sum() + (self.W2 ** 2).sum())
        return ce

    def loss_and_grads(
        self, x: np.ndarray, y: np.ndarray, l2: float = 0.0
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
        """Mean cross-entropy loss, its exact gradients, and probabilities.

        For softmax + cross-entropy the output-layer error simplifies to
        ``dlogits = (probs - one_hot(y)) / n``; the rest is the chain rule
        through the linear layer, the ReLU mask, and the first linear layer.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n = len(x)
        probs, (_, z1, a1, _) = self._forward(x)

        eps = 1e-12
        ce = -float(np.log(probs[np.arange(n), y] + eps).mean())
        loss = ce
        if l2:
            loss += 0.5 * l2 * float((self.W1 ** 2).sum() + (self.W2 ** 2).sum())

        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n                                     # (n, classes)

        dW2 = a1.T @ dlogits + l2 * self.W2              # (hidden, classes)
        db2 = dlogits.sum(axis=0)                        # (classes,)

        da1 = dlogits @ self.W2.T                        # (n, hidden)
        dz1 = da1 * (z1 > 0)                             # ReLU derivative
        dW1 = x.T @ dz1 + l2 * self.W1                   # (input, hidden)
        db1 = dz1.sum(axis=0)                            # (hidden,)

        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}, probs
