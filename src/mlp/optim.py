"""Optimizers implemented by hand: Adam and SGD with momentum.

Both operate on a plain ``dict[str, np.ndarray]`` of parameters and update
the arrays in place, so they stay decoupled from the model class.
"""

from __future__ import annotations

import numpy as np


class Adam:
    """Adam (Kingma & Ba, 2015) with bias correction, implemented manually."""

    def __init__(
        self,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}

    def step(self, params: dict[str, np.ndarray],
             grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for name, param in params.items():
            grad = grads[name]
            if name not in self._m:
                self._m[name] = np.zeros_like(param)
                self._v[name] = np.zeros_like(param)
            m, v = self._m[name], self._v[name]
            m[:] = self.beta1 * m + (1.0 - self.beta1) * grad
            v[:] = self.beta2 * v + (1.0 - self.beta2) * grad ** 2
            m_hat = m / (1.0 - self.beta1 ** self.t)
            v_hat = v / (1.0 - self.beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class SGDMomentum:
    """Mini-batch SGD with heavy-ball momentum (Polyak, 1964)."""

    def __init__(self, lr: float = 0.05, momentum: float = 0.9) -> None:
        self.lr = lr
        self.momentum = momentum
        self._velocity: dict[str, np.ndarray] = {}

    def step(self, params: dict[str, np.ndarray],
             grads: dict[str, np.ndarray]) -> None:
        for name, param in params.items():
            if name not in self._velocity:
                self._velocity[name] = np.zeros_like(param)
            velocity = self._velocity[name]
            velocity[:] = self.momentum * velocity - self.lr * grads[name]
            param += velocity
