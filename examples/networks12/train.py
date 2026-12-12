# SPDX-License-Identifier: Apache-2.0
"""Train small Optdigits networks on the official train split using NumPy only."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from examples.digits.train import ARCHIVE, load_rows


NETWORKS = ("transformer1", "transformer2", "vision")
EPS = np.float32(2.0 ** -10)
ATTENTION_SCALE = np.float32(32 ** -0.5)


def data(path):
    archive = path.read_bytes()
    if sha256(archive).hexdigest() != ARCHIVE:
        raise ValueError("Optdigits archive does not match the pinned official split")
    with ZipFile(BytesIO(archive)) as zipped:
        train = np.array(load_rows(zipped, "optdigits.tra", 3823), dtype=np.int8)
        test = np.array(load_rows(zipped, "optdigits.tes", 1797), dtype=np.int8)
    return (train[:, :-1], train[:, -1]), (test[:, :-1], test[:, -1])


def input_rows(pixels, network):
    """Convert an ordered image batch to fixed FP32 rows without learnable state."""
    images = np.asarray(pixels, dtype=np.float32).reshape(-1, 8, 8) / 8
    if network == "vision":
        images = np.pad(images, ((0, 0), (1, 1), (1, 1)))
        patches = [images[:, y:y + 4, x:x + 4].reshape(-1, 16) for y in range(0, 8, 2) for x in range(0, 8, 2)]
        rows = np.zeros((len(images), 16, 32), dtype=np.float32)
        rows[:, :, :16] = np.stack(patches, axis=1)
        rows[:, :, 16:] = np.eye(16, dtype=np.float32)
        return rows
    if network not in NETWORKS:
        raise ValueError("unknown network")
    rows = np.zeros((len(images), 8, 32), dtype=np.float32)
    rows[:, :, :8] = images
    rows[:, :, 8:16] = np.eye(8, dtype=np.float32)
    return rows


def weight_shapes(network):
    if network == "vision":
        return {"patch": (32, 64), "point": (64, 32), "head": (32, 10)}
    blocks = {f"b{i}.{name}": shape for i in range(int(network[-1])) for name, shape in
              (("q", (32, 32)), ("k", (32, 32)), ("v", (32, 32)), ("o", (32, 32)),
               ("ff1", (32, 64)), ("ff2", (64, 32)))}
    return dict(blocks, head=(32, 10))


def rows_rms(x):
    factor = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return x * factor, factor


def rms_gradient(dy, y, factor):
    return (dy - y * np.mean(dy * y, axis=-1, keepdims=True)) * factor


def softmax(x):
    numerators = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return numerators / np.sum(numerators, axis=-1, keepdims=True)


def weight_gradient(x, dy):
    return x.reshape(-1, x.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])


def forward_transformer(x, w):
    blocks = []
    for i in range((len(w) - 1) // 6):
        b = f"b{i}."
        norm, factor = rows_rms(x)
        q, k, v = (norm @ w[b + key] for key in ("q", "k", "v"))
        a = softmax((q @ k.swapaxes(-1, -2)) * ATTENTION_SCALE)
        context = a @ v
        residual = x + context @ w[b + "o"]
        norm2, factor2 = rows_rms(residual)
        hidden = np.maximum(norm2 @ w[b + "ff1"], 0)
        x = residual + hidden @ w[b + "ff2"]
        blocks.append((norm, factor, q, k, v, a, context, norm2, factor2, hidden))
    return x[:, 0] @ w["head"], (x, blocks)


def backward_transformer(w, cache, dy):
    x, blocks = cache
    grads = {"head": x[:, 0].T @ dy}
    dx = np.zeros_like(x)
    dx[:, 0] = dy @ w["head"].T
    for i in reversed(range(len(blocks))):
        b = f"b{i}."
        norm, factor, q, k, v, a, context, norm2, factor2, hidden = blocks[i]
        grads[b + "ff2"] = weight_gradient(hidden, dx)
        dh = (dx @ w[b + "ff2"].T) * (hidden > 0)
        grads[b + "ff1"] = weight_gradient(norm2, dh)
        dr = dx + rms_gradient(dh @ w[b + "ff1"].T, norm2, factor2)
        grads[b + "o"] = weight_gradient(context, dr)
        dc = dr @ w[b + "o"].T
        dv = a.swapaxes(-1, -2) @ dc
        da = dc @ v.swapaxes(-1, -2)
        ds = a * (da - np.sum(da * a, axis=-1, keepdims=True)) * ATTENTION_SCALE
        dq, dk = ds @ k, ds.swapaxes(-1, -2) @ q
        dn = np.zeros_like(norm)
        for key, d in (("q", dq), ("k", dk), ("v", dv)):
            grads[b + key] = weight_gradient(norm, d)
            dn += d @ w[b + key].T
        dx = dr + rms_gradient(dn, norm, factor)
    return grads


def forward_vision(x, w):
    first = np.maximum(x @ w["patch"], 0)
    second = np.maximum(first @ w["point"], 0)
    return (second @ w["head"]).sum(axis=1), (x, first, second)


def backward_vision(w, cache, dy):
    x, first, second = cache
    d = np.broadcast_to(dy[:, None, :], (*second.shape[:2], dy.shape[-1]))
    dsecond = (d @ w["head"].T) * (second > 0)
    dfirst = (dsecond @ w["point"].T) * (first > 0)
    return {"head": weight_gradient(second, d), "point": weight_gradient(first, dsecond),
            "patch": weight_gradient(x, dfirst)}


def train(network, pixels, labels, *, seed, epochs, batch, learning_rate):
    rng = np.random.default_rng(seed)
    x = input_rows(pixels, network)
    w = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32((2 / sum(shape)) ** 0.5)
         for name, shape in weight_shapes(network).items()}
    first = {name: np.zeros_like(v) for name, v in w.items()}
    second = {name: np.zeros_like(v) for name, v in w.items()}
    forward, backward = ((forward_vision, backward_vision) if network == "vision" else (forward_transformer, backward_transformer))
    step = 0
    for epoch in range(epochs):
        permutation = rng.permutation(len(x))
        eta = learning_rate * (0.25 + 0.75 * (1 - epoch / epochs))
        for start in range(0, len(x), batch):
            indices = permutation[start:start + batch]
            output, cache = forward(x[indices], w)
            delta = softmax(output)
            delta[np.arange(len(indices)), labels[indices]] -= 1
            grads = backward(w, cache, delta / len(indices))
            step += 1
            for name in w:
                g = grads[name]
                first[name] *= np.float32(0.9)
                first[name] += np.float32(0.1) * g
                second[name] *= np.float32(0.999)
                second[name] += np.float32(0.001) * g * g
                velocity = first[name] / (1 - 0.9 ** step)
                speed = np.sqrt(second[name] / (1 - 0.999 ** step))
                w[name] -= np.float32(eta) * velocity / (speed + np.float32(1e-8))
    if not all(np.isfinite(p).all() for p in w.values()):
        raise ArithmeticError("training diverged")
    return w


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--network", action="append", choices=NETWORKS)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=1212)
    p.add_argument("--learning-rate", type=float, default=0.003)
    args = p.parse_args()
    if min(args.epochs, args.batch) < 1 or not 0 < args.learning_rate <= 0.1:
        p.error("invalid training configuration")
    from .reference import export

    train_data, test_data = data(args.dataset)
    for network in args.network or NETWORKS:
        options = dict(seed=args.seed, epochs=args.epochs, batch=args.batch, learning_rate=args.learning_rate)
        weights = train(network, *train_data, **options)
        result = export(args.output / network, network, weights, train_data, test_data, options)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
