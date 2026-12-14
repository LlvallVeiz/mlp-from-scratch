"""Fashion-MNIST download and IDX parsing, written from scratch.

The dataset is fetched from the official Fashion-MNIST host linked by the
zalandoresearch/fashion-mnist repository. Nothing here depends on a dataset
library: the IDX binary format is parsed directly with ``struct``/``numpy``.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

IMAGE_MAGIC = 2051  # 0x00000803
LABEL_MAGIC = 2049  # 0x00000801


def download_dataset(data_dir: str | Path = "data") -> list[Path]:
    """Download the four official .gz files into ``data_dir`` (skips existing)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name in FILES:
        dest = data_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"already present: {dest}")
        else:
            url = BASE_URL + name
            print(f"downloading {url} -> {dest}")
            urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed official URL
        paths.append(dest)
    return paths


def _read_bytes(source: str | Path | bytes) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        # Accept both raw IDX bytes and gzipped IDX bytes (used by tests).
        return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    path = Path(source)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            return fh.read()
    return path.read_bytes()


def parse_idx_images(source: str | Path | bytes) -> np.ndarray:
    """Parse an IDX image file into a uint8 array of shape (n, rows, cols)."""
    raw = _read_bytes(source)
    if len(raw) < 16:
        raise ValueError("IDX image file too short for its 16-byte header")
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != IMAGE_MAGIC:
        raise ValueError(f"bad IDX image magic {magic}, expected {IMAGE_MAGIC}")
    expected = 16 + count * rows * cols
    if len(raw) < expected:
        raise ValueError(f"IDX image file truncated: {len(raw)} < {expected} bytes")
    pixels = np.frombuffer(raw[16:expected], dtype=np.uint8)
    return pixels.reshape(count, rows, cols).copy()


def parse_idx_labels(source: str | Path | bytes) -> np.ndarray:
    """Parse an IDX label file into a uint8 array of shape (n,)."""
    raw = _read_bytes(source)
    if len(raw) < 8:
        raise ValueError("IDX label file too short for its 8-byte header")
    magic, count = struct.unpack(">II", raw[:8])
    if magic != LABEL_MAGIC:
        raise ValueError(f"bad IDX label magic {magic}, expected {LABEL_MAGIC}")
    expected = 8 + count
    if len(raw) < expected:
        raise ValueError(f"IDX label file truncated: {len(raw)} < {expected} bytes")
    return np.frombuffer(raw[8:expected], dtype=np.uint8).copy()


def load_fashion_mnist(data_dir: str | Path = "data"):
    """Load Fashion-MNIST as flattened float32 images in [0, 1].

    Returns ``(x_train, y_train, x_test, y_test)`` with shapes
    ``(60000, 784)``, ``(60000,)``, ``(10000, 784)``, ``(10000,)``.
    """
    data_dir = Path(data_dir)
    missing = [name for name in FILES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {missing} in {data_dir}; run scripts/download_data.py first"
        )
    x_train = parse_idx_images(data_dir / FILES[0]).reshape(-1, 28 * 28)
    y_train = parse_idx_labels(data_dir / FILES[1]).astype(np.int64)
    x_test = parse_idx_images(data_dir / FILES[2]).reshape(-1, 28 * 28)
    y_test = parse_idx_labels(data_dir / FILES[3]).astype(np.int64)
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("image/label count mismatch in Fashion-MNIST files")
    return (
        x_train.astype(np.float32) / 255.0,
        y_train,
        x_test.astype(np.float32) / 255.0,
        y_test,
    )


def one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """One-hot encode integer labels as float32 rows."""
    labels = np.asarray(labels, dtype=np.int64)
    out = np.zeros((len(labels), num_classes), dtype=np.float32)
    out[np.arange(len(labels)), labels] = 1.0
    return out
