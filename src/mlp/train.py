"""Mini-batch training loop: shuffled batches, Adam, cosine LR decay,
and a held-out validation split carved from the training set.

The 10,000-example test set is never touched during training or model
selection; it is evaluated once at the end (see ``cli.py``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .evaluate import accuracy
from .model import MLP
from .optim import Adam


@dataclass
class TrainConfig:
    hidden_dim: int = 128
    epochs: int = 15
    batch_size: int = 128
    lr: float = 1.5e-3
    l2: float = 1e-4
    val_size: int = 5_000
    seed: int = 42


def _evaluate(model: MLP, x: np.ndarray, y: np.ndarray,
              batch_size: int = 5_000) -> tuple[float, float]:
    """Mean loss and accuracy over a full split, computed in chunks."""
    losses, correct = 0.0, 0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size], y[start:start + batch_size]
        losses += model.loss(xb, yb) * len(xb)
        correct += int((model.predict(xb) == yb).sum())
    return losses / len(x), correct / len(x)


def train_model(x_train: np.ndarray, y_train: np.ndarray,
                config: TrainConfig) -> tuple[MLP, list[dict], dict]:
    """Train an MLP; return (model, per-epoch history, split info)."""
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(len(x_train))
    val_idx, train_idx = order[:config.val_size], order[config.val_size:]
    x_tr, y_tr = x_train[train_idx], y_train[train_idx]
    x_val, y_val = x_train[val_idx], y_train[val_idx]

    model = MLP(input_dim=x_train.shape[1], hidden_dim=config.hidden_dim,
                num_classes=int(y_train.max()) + 1, seed=config.seed)
    optimizer = Adam(lr=config.lr)
    history: list[dict] = []

    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        # Cosine decay from config.lr to ~0 across the run.
        optimizer.lr = config.lr * 0.5 * (
            1.0 + np.cos(np.pi * (epoch - 1) / config.epochs)
        )
        shuffled = rng.permutation(len(x_tr))
        # Online train metrics: accumulated from each batch's forward pass
        # (weights still updating), so no extra pass over 55k images.
        seen, loss_sum, correct = 0, 0.0, 0
        for start in range(0, len(x_tr), config.batch_size):
            idx = shuffled[start:start + config.batch_size]
            batch_loss, grads, probs = model.loss_and_grads(
                x_tr[idx], y_tr[idx], l2=config.l2)
            penalty = 0.5 * config.l2 * float(
                (model.W1 ** 2).sum() + (model.W2 ** 2).sum())
            loss_sum += (batch_loss - penalty) * len(idx)  # pure cross-entropy
            correct += int((np.argmax(probs, axis=1) == y_tr[idx]).sum())
            seen += len(idx)
            optimizer.step(model.params(), grads)

        train_loss, train_acc = loss_sum / seen, correct / seen
        val_loss, val_acc = _evaluate(model, x_val, y_val)
        record = {
            "epoch": epoch,
            "lr": float(optimizer.lr),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "seconds": round(time.perf_counter() - started, 2),
        }
        history.append(record)
        print(
            f"epoch {epoch:>2}/{config.epochs}  lr {record['lr']:.2e}  "
            f"train loss {train_loss:.4f} acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}  "
            f"({record['seconds']:.1f}s)"
        )

    split = {"train_size": int(len(x_tr)), "val_size": int(len(x_val))}
    return model, history, split
