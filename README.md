# mlp-from-scratch

![MLP preview: training curves, confusion matrix, and sample Fashion-MNIST predictions with class probabilities](assets/preview.png)

*Real output of the verified run below (seed 42): 15 epochs of a
784→128 ReLU→10 softmax network written in pure NumPy reaches
**88.72% test accuracy (8,872/10,000)** on
Fashion-MNIST. Top: training/validation curves and the confusion matrix.
Bottom: sample test predictions with full class-probability bars —
including two mistakes, both upper-body garments, where this model
genuinely struggles.*

A multilayer perceptron implemented **from first principles in NumPy** —
no PyTorch, no TensorFlow, no scikit-learn, no autograd. The IDX dataset
parser, He initialization, forward pass, softmax cross-entropy loss,
backpropagation, Adam optimizer, mini-batch training loop, and every
evaluation metric are hand-written and unit-tested, including a numerical
gradient check that proves the backprop gradients are exact.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Why it matters

Frameworks make neural networks a few lines of code, which also makes them
easy to use without understanding. This project removes the framework:
every gradient is derived on paper (see `docs/RESEARCH.md`), implemented
as explicit matrix operations, and verified against finite differences.
The result is a transparent, reproducible image classifier — 101,770
parameters trained on 55,000 real Fashion-MNIST images — that shows
exactly what `model.fit()` does under the hood, and where a plain MLP's
limits are (flattened pixels, no spatial awareness, shirt-like classes
confusing each other).

**Skills:** Python · NumPy · neural networks from scratch · backpropagation
· Adam optimization · He initialization · softmax cross-entropy ·
mini-batch training · numerical gradient checking · confusion matrix &
per-class precision/recall/F1 · binary file-format parsing (IDX) ·
reproducible ML experiments · matplotlib visualization from real run output

## Results (verified run, seed 42)

- Architecture: **784 → 128 ReLU → 10 softmax**, 101,770 parameters
- Data: Fashion-MNIST official release — 55,000 train / 5,000 validation
  (held out from train) / 10,000 test, pixels scaled to [0, 1]
- Training: Adam (hand-written, β₁=0.9, β₂=0.999), lr 1.5e-3 with cosine
  decay, batch size 128, L2 λ=1e-4, He initialization, 15 epochs
- Final epoch: train accuracy 91.88% (online), validation
  accuracy 89.72%
- **Test: accuracy 88.72% (8,872/10,000 correct),
  loss 0.3171** — evaluated once, after training
- Training wall time on this machine: 1,053 s (shared CPU,
  float64); full log in `examples/demo-output.txt`, every number above in
  `examples/metrics.json`

Per-class test performance:

| class | precision | recall | F1 | support |
|-------|----------:|-------:|---:|--------:|
| T-shirt/top | 0.840 | 0.843 | 0.841 | 1000 |
| Trouser | 0.988 | 0.965 | 0.976 | 1000 |
| Pullover | 0.804 | 0.802 | 0.803 | 1000 |
| Dress | 0.869 | 0.908 | 0.888 | 1000 |
| Coat | 0.797 | 0.805 | 0.801 | 1000 |
| Sandal | 0.968 | 0.965 | 0.966 | 1000 |
| Shirt | 0.724 | 0.699 | 0.711 | 1000 |
| Sneaker | 0.945 | 0.954 | 0.950 | 1000 |
| Bag | 0.977 | 0.969 | 0.973 | 1000 |
| Ankle boot | 0.959 | 0.962 | 0.961 | 1000 |

Most-confused pairs (true → predicted): Shirt → T-shirt/top (120), T-shirt/top → Shirt (105), Pullover → Coat (99), Coat → Pullover (88), Shirt → Pullover (76).
Trouser, Sandal, Sneaker, Bag, and Ankle boot are nearly solved;
Shirt vs T-shirt/top vs Pullover vs Coat is where the errors live —
expected for 28×28 silhouettes with no spatial features.

## How it works

```
x (784) ──W1,b1──▶ z1 (128) ──ReLU──▶ a1 (128) ──W2,b2──▶ logits (10) ──softmax──▶ p
```

Softmax + cross-entropy gives the clean output-layer gradient
`dlogits = (p − one_hot(y)) / n`; the rest is the chain rule through the
second linear layer, the ReLU mask `1[z1 > 0]`, and the first linear
layer. Full derivations, design decisions, and references are in
[`docs/RESEARCH.md`](docs/RESEARCH.md).

| file | what it does |
|------|--------------|
| `src/mlp/data.py` | official-host download + IDX binary parser |
| `src/mlp/model.py` | MLP: He init, forward, loss, hand-derived backprop |
| `src/mlp/optim.py` | Adam and SGD-with-momentum, implemented manually |
| `src/mlp/train.py` | mini-batch loop, cosine LR decay, validation split |
| `src/mlp/evaluate.py` | accuracy, confusion matrix, precision/recall/F1 |
| `src/mlp/cli.py` | `download` / `train` commands, metrics JSON output |
| `scripts/download_data.py` | fetch Fashion-MNIST into `data/` (gitignored) |
| `scripts/make_preview.py` | render `assets/preview.png` from real metrics |
| `tests/` | 20 unit tests, incl. numerical gradient check |

## Quickstart

```bash
pip install -r requirements.txt

make download   # Fashion-MNIST from the official host -> data/ (~30 MB)
make test       # 20 unit tests (no dataset needed)
make train      # 15 epochs, writes examples/metrics.json
make preview    # renders assets/preview.png from that run
```

Or directly:

```bash
PYTHONPATH=src python3 -m mlp.cli download --data-dir data
PYTHONPATH=src python3 -m mlp.cli train --data-dir data --epochs 15 \
    --out examples/metrics.json
```

Useful flags: `--hidden`, `--batch-size`, `--lr`, `--l2`, `--seed`,
`--val-size`. The dataset is never committed (`data/` is gitignored).

## Verification

- **Gradient check:** analytic gradients match central finite differences
  with relative error < 1e-6 for every parameter (`tests/test_model.py`).
- **IDX parser:** tested on synthetic in-memory fixtures, including
  gzipped input, bad magic numbers, and truncated files.
- **Optimizers/metrics:** Adam's first step, quadratic minimization,
  momentum acceleration, and hand-computed confusion-matrix metrics.
- **Honest evaluation:** validation is carved from the training set; the
  test set is touched once, at the end. All reported numbers come from
  `examples/metrics.json` produced by the actual run.

## Limitations

Single hidden layer on flattened pixels — no convolution, augmentation, or
ensembling, so shirt-like classes will keep confusing each other. float64
training (chosen for exact gradient checking) is slower than float32.
One seed, one run: the accuracy above is that run's measured number.

## References

- Xiao, Rasul & Vollgraf (2017), *Fashion-MNIST* —
  https://arxiv.org/abs/1708.07747 ·
  https://github.com/zalandoresearch/fashion-mnist
- Rumelhart, Hinton & Williams (1986), *Learning representations by
  back-propagating errors*, Nature 323 — https://doi.org/10.1038/323533a0
- He et al. (2015), *Delving deep into rectifiers* —
  https://arxiv.org/abs/1502.01852
- Kingma & Ba (2015), *Adam* — https://arxiv.org/abs/1412.6980

## License

MIT — see [LICENSE](LICENSE). Fashion-MNIST itself is © Zalando Research,
distributed under the MIT license via the repository above.
