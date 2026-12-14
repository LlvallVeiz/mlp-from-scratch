"""Classification metrics computed from scratch: accuracy, confusion
matrix, and per-class precision / recall / F1."""

from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int = 10) -> np.ndarray:
    """``cm[i, j]`` = number of examples of class ``i`` predicted as ``j``."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_metrics(cm: np.ndarray) -> list[dict[str, float]]:
    """Precision, recall, F1, and support for every class in ``cm``."""
    rows = []
    for i in range(cm.shape[0]):
        tp = int(cm[i, i])
        support = int(cm[i].sum())          # true examples of class i
        predicted = int(cm[:, i].sum())     # examples predicted as class i
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        rows.append({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })
    return rows


def top_confused_pairs(cm: np.ndarray, class_names: list[str],
                       k: int = 5) -> list[dict]:
    """The ``k`` largest off-diagonal confusion counts, most frequent first."""
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append({
                    "true": class_names[i],
                    "predicted": class_names[j],
                    "count": int(cm[i, j]),
                })
    pairs.sort(key=lambda p: p["count"], reverse=True)
    return pairs[:k]


def classification_report(cm: np.ndarray, class_names: list[str]) -> str:
    """Plain-text per-class report (no sklearn)."""
    metrics = per_class_metrics(cm)
    lines = [f"{'class':<14}{'prec':>7}{'recall':>8}{'f1':>7}{'support':>9}"]
    for name, m in zip(class_names, metrics):
        lines.append(
            f"{name:<14}{m['precision']:>7.3f}{m['recall']:>8.3f}"
            f"{m['f1']:>7.3f}{m['support']:>9d}"
        )
    total = int(cm.sum())
    correct = int(np.trace(cm))
    lines.append(f"{'accuracy':<14}{'':>7}{'':>8}{correct / total:>7.3f}{total:>9d}")
    return "\n".join(lines)
