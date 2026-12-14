"""Command-line entry point.

    python -m mlp.cli download --data-dir data
    python -m mlp.cli train --data-dir data --epochs 15 \
        --out examples/metrics.json

Training prints one line per epoch, evaluates once on the untouched test
set, and writes every number the README/preview cite into a metrics JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import CLASS_NAMES, download_dataset, load_fashion_mnist
from .evaluate import (
    accuracy,
    classification_report,
    confusion_matrix,
    per_class_metrics,
    top_confused_pairs,
)
from .model import MLP
from .train import TrainConfig, _evaluate, train_model


def _sample_predictions(model: MLP, x_test: np.ndarray, y_test: np.ndarray,
                        probs: np.ndarray) -> list[dict]:
    """Deterministic showcase set: first correct example of each class,
    plus the first two mistakes — with full class probabilities."""
    pred = np.argmax(probs, axis=1)
    chosen: list[int] = []
    for cls in range(len(CLASS_NAMES)):
        hits = np.flatnonzero((y_test == cls) & (pred == cls))
        if len(hits):
            chosen.append(int(hits[0]))
    mistakes = np.flatnonzero(pred != y_test)[:2]
    chosen.extend(int(i) for i in mistakes)
    return [
        {
            "test_index": i,
            "true_label": int(y_test[i]),
            "true_class": CLASS_NAMES[y_test[i]],
            "predicted_label": int(pred[i]),
            "predicted_class": CLASS_NAMES[pred[i]],
            "correct": bool(pred[i] == y_test[i]),
            "probabilities": [round(float(p), 6) for p in probs[i]],
        }
        for i in chosen
    ]


def cmd_download(args: argparse.Namespace) -> None:
    for path in download_dataset(args.data_dir):
        print(f"{path}  {path.stat().st_size:,} bytes")


def cmd_train(args: argparse.Namespace) -> None:
    config = TrainConfig(
        hidden_dim=args.hidden, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, l2=args.l2, val_size=args.val_size, seed=args.seed,
    )
    x_train, y_train, x_test, y_test = load_fashion_mnist(args.data_dir)
    print(f"train {x_train.shape}  test {x_test.shape}  "
          f"architecture 784->{config.hidden_dim} ReLU->10 softmax")

    started = time.perf_counter()
    model, history, split = train_model(x_train, y_train, config)
    train_seconds = round(time.perf_counter() - started, 2)

    test_loss, test_acc = _evaluate(model, x_test, y_test)
    probs = np.vstack([
        model.predict_proba(x_test[s:s + 5000])
        for s in range(0, len(x_test), 5000)
    ])
    y_pred = np.argmax(probs, axis=1)
    cm = confusion_matrix(y_test, y_pred, num_classes=len(CLASS_NAMES))
    samples = _sample_predictions(model, x_test, y_test, probs)

    print(f"\ntest loss {test_loss:.4f}  test accuracy {test_acc:.4f} "
          f"({int((y_pred == y_test).sum()):,}/{len(y_test):,} correct)")
    print(classification_report(cm, CLASS_NAMES))
    print("\nsample predictions:")
    for s in samples:
        top = max(s["probabilities"])
        mark = "ok " if s["correct"] else "MISS"
        print(f"  [{mark}] test #{s['test_index']:<5} true {s['true_class']:<12} "
              f"pred {s['predicted_class']:<12} p={top:.3f}")

    metrics = {
        "dataset": "Fashion-MNIST (official zalando-research release)",
        "architecture": f"784->{config.hidden_dim} ReLU->10 softmax",
        "parameters": model.num_parameters,
        "config": {
            "hidden_dim": config.hidden_dim, "epochs": config.epochs,
            "batch_size": config.batch_size, "optimizer": "Adam (manual)",
            "lr": config.lr, "lr_schedule": "cosine decay",
            "l2": config.l2, "seed": config.seed,
            "init": "He (sqrt(2/fan_in))",
        },
        "split": {**split, "test_size": int(len(x_test))},
        "train_seconds": train_seconds,
        "history": history,
        "test": {
            "loss": test_loss,
            "accuracy": test_acc,
            "correct": int((y_pred == y_test).sum()),
            "total": int(len(y_test)),
        },
        "class_names": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
        "per_class": [
            {"class": name, **m}
            for name, m in zip(CLASS_NAMES, per_class_metrics(cm))
        ],
        "top_confused_pairs": top_confused_pairs(cm, CLASS_NAMES),
        "sample_predictions": samples,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"\nmetrics written to {out}")
    assert abs(accuracy(y_test, y_pred) - test_acc) < 1e-12


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mlp", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="download Fashion-MNIST (official host)")
    p_dl.add_argument("--data-dir", default="data")
    p_dl.set_defaults(func=cmd_download)

    p_tr = sub.add_parser("train", help="train + evaluate on the test set")
    p_tr.add_argument("--data-dir", default="data")
    p_tr.add_argument("--epochs", type=int, default=15)
    p_tr.add_argument("--hidden", type=int, default=128)
    p_tr.add_argument("--batch-size", type=int, default=128)
    p_tr.add_argument("--lr", type=float, default=1.5e-3)
    p_tr.add_argument("--l2", type=float, default=1e-4)
    p_tr.add_argument("--val-size", type=int, default=5_000)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--out", default="examples/metrics.json")
    p_tr.set_defaults(func=cmd_train)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
