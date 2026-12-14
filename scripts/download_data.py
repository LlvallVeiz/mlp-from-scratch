#!/usr/bin/env python3
"""Download Fashion-MNIST from the official host into ``data/``.

Source: https://github.com/zalandoresearch/fashion-mnist
Files:  http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/
The dataset itself is gitignored and never committed to this repository.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlp.data import download_dataset  # noqa: E402

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data"
    for path in download_dataset(target):
        print(f"{path}  {path.stat().st_size:,} bytes")
