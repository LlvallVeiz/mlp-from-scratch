# Research notes — MLP from scratch on Fashion-MNIST

## Problem

Classify 28×28 grayscale clothing images into 10 categories (T-shirt/top,
Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).
The point of this project is not the leaderboard score — it is implementing
every piece a framework normally hides: data parsing, initialization,
forward pass, loss, backpropagation, optimizer, training loop, and metrics,
in plain NumPy, and verifying the gradients numerically.

## Dataset

Fashion-MNIST (Xiao, Rasul & Vollgraf, 2017) is a drop-in replacement for
MNIST with the same 60,000 train / 10,000 test split and 28×28 format, but
with clothing items instead of digits, making it a harder and more realistic
benchmark. Files are downloaded from the official host linked by the
dataset repository and parsed directly from the IDX binary format
(big-endian header: magic 2051 for images, 2049 for labels) — see
`src/mlp/data.py`. The dataset is not committed to this repository
(`data/` is gitignored); `scripts/download_data.py` fetches it.

- Repository: https://github.com/zalandoresearch/fashion-mnist
- Paper: https://arxiv.org/abs/1708.07747
- File host: http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/

## Model

```
x (784) ──W1,b1──▶ z1 (128) ──ReLU──▶ a1 (128) ──W2,b2──▶ logits (10) ──softmax──▶ p
```

101,770 parameters (784·128 + 128 + 128·10 + 10). Pixels are scaled to
[0, 1] and flattened; no augmentation, no convolution — spatial structure is
deliberately ignored so the network itself is the whole story.

### Forward pass

- `z1 = x·W1 + b1`, `a1 = max(z1, 0)` (ReLU)
- `logits = a1·W2 + b2`
- `p = softmax(logits)`, computed after subtracting the row maximum so
  `exp` never overflows (shift-invariance of softmax).

### Loss

Mean cross-entropy over a mini-batch, plus a small L2 penalty on the weight
matrices only (λ = 1e-4):

```
L = -(1/n) Σ log p[i, y_i]  +  (λ/2)(||W1||² + ||W2||²)
```

### Backpropagation (Rumelhart, Hinton & Williams, 1986)

Softmax + cross-entropy has the well-known simplification

```
dlogits = (p − one_hot(y)) / n
```

after which the chain rule gives, with `⊙` element-wise:

```
dW2 = a1ᵀ·dlogits + λW2        db2 = Σ dlogits
dz1 = (dlogits·W2ᵀ) ⊙ 1[z1 > 0]
dW1 = xᵀ·dz1 + λW1             db1 = Σ dz1
```

These analytic gradients are verified against central finite differences in
`tests/test_model.py` (relative error < 1e-6 on every parameter), so the
training signal is provably the gradient of the stated loss.

### Initialization — He et al. (2015)

`W ~ N(0, 2/fan_in)`. ReLU zeroes roughly half its inputs, halving the
variance of activations each layer; the factor 2 compensates, keeping
signal magnitude roughly constant forward and backward. Biases start at 0.

- Paper: https://arxiv.org/abs/1502.01852

### Optimizer — Adam (Kingma & Ba, 2015), implemented manually

Per-parameter first/second moment estimates with bias correction:

```
m ← β1·m + (1−β1)·g          v ← β2·v + (1−β2)·g²
m̂ = m/(1−β1ᵗ)                v̂ = v/(1−β2ᵗ)
θ ← θ − lr · m̂/(√v̂ + ε)
```

β1 = 0.9, β2 = 0.999, ε = 1e-8, initial lr = 1.5e-3 with cosine decay to ~0
over the run, mini-batches of 128 shuffled each epoch. SGD with momentum
(Polyak, 1964) is also implemented in `src/mlp/optim.py` for comparison.

- Paper: https://arxiv.org/abs/1412.6980

### Backpropagation reference

Rumelhart, D. E., Hinton, G. E. & Williams, R. J. (1986). Learning
representations by back-propagating errors. *Nature* 323, 533–536.
https://doi.org/10.1038/323533a0

## Evaluation protocol

- 5,000 of the 60,000 training images are held out as validation
  (seed 42 shuffle); the model trains on the remaining 55,000.
- The 10,000-image test set is evaluated **once**, after training, and is
  never used for tuning inside the run.
- Reported: test loss/accuracy, full confusion matrix, per-class
  precision/recall/F1, most-confused class pairs, and sample predictions
  with complete probability vectors (`examples/metrics.json`).

## Expected failure modes

Upper-body garments (Shirt vs T-shirt/top vs Pullover vs Coat) share
silhouettes at 28×28, so most errors concentrate there, while Trouser,
Sandal, Sneaker, Bag, and Ankle boot have distinctive shapes and are
classified near-perfectly. The confusion matrix in the preview shows this
directly. A convolutional network would exploit locality and score higher;
that is out of scope here — this project isolates the MLP mechanics.

## Limitations

- Single hidden layer, flattened pixels, no augmentation or ensembling.
- float64 training (chosen for clean gradient checking) is slower than
  float32; still only minutes on CPU for 15 epochs.
- One seed, one run: the reported accuracy is that run's measured number,
  not an average over seeds.
