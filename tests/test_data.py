"""IDX parser tests on synthetic in-memory fixtures (no dataset needed)."""

import gzip
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlp.data import one_hot, parse_idx_images, parse_idx_labels  # noqa: E402


def make_idx_images(pixels: np.ndarray) -> bytes:
    n, rows, cols = pixels.shape
    return struct.pack(">IIII", 2051, n, rows, cols) + pixels.tobytes()


def make_idx_labels(labels: np.ndarray) -> bytes:
    return struct.pack(">II", 2049, len(labels)) + labels.tobytes()


class TestIdxParser(unittest.TestCase):
    def test_parse_images_roundtrip(self):
        pixels = (np.arange(2 * 3 * 4, dtype=np.uint8) * 7).reshape(2, 3, 4)
        parsed = parse_idx_images(make_idx_images(pixels))
        self.assertEqual(parsed.shape, (2, 3, 4))
        np.testing.assert_array_equal(parsed, pixels)

    def test_parse_labels_roundtrip(self):
        labels = np.array([0, 9, 3, 3], dtype=np.uint8)
        np.testing.assert_array_equal(
            parse_idx_labels(make_idx_labels(labels)), labels)

    def test_parse_gzipped_bytes(self):
        pixels = np.full((1, 2, 2), 255, dtype=np.uint8)
        parsed = parse_idx_images(gzip.compress(make_idx_images(pixels)))
        np.testing.assert_array_equal(parsed, pixels)

    def test_bad_magic_rejected(self):
        bad = struct.pack(">IIII", 1234, 1, 2, 2) + b"\x00" * 4
        with self.assertRaises(ValueError):
            parse_idx_images(bad)
        bad_labels = struct.pack(">II", 2051, 1) + b"\x00"
        with self.assertRaises(ValueError):
            parse_idx_labels(bad_labels)

    def test_truncated_file_rejected(self):
        truncated = struct.pack(">IIII", 2051, 10, 28, 28) + b"\x00" * 100
        with self.assertRaises(ValueError):
            parse_idx_images(truncated)

    def test_one_hot(self):
        encoded = one_hot(np.array([0, 2]), num_classes=3)
        np.testing.assert_array_equal(
            encoded, np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
