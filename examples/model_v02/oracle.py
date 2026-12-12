"""Direct double-precision arithmetic oracle for the stored GGUF values.

This implementation shares the frontend's checked metadata and tensor mapping.
It does not share graph building, lowering, kernel functions, or KV updates.
"""

from __future__ import annotations

import numpy as np

from .gguf import Q8_0


def _dequant(packed):
    scale_bits = np.asarray(packed[..., 0], dtype=np.uint16)
    scale_bits |= np.asarray(packed[..., 1], dtype=np.uint16) << 8
    scale = scale_bits.view(np.float16).astype(np.float64)
    values = packed[..., 2:].view(np.int8).astype(np.float64)
    return (scale[..., None] * values).reshape(len(packed), -1)


class Oracle:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.config = checkpoint.config
        self.length = 0
        self.cache = [None] * self.config.layers
        self.layers = ()

    def weight_rows(self, name, rows):
        storage = self.checkpoint.gguf.tensor(name)
        if self.checkpoint.gguf.tensors[name].ggml_type == Q8_0:
            return _dequant(storage[rows])
        return storage[rows].astype(np.float64)

    def rms(self, inputs, gamma):
        norm = np.linalg.norm(inputs, axis=1, keepdims=True)
        denominator = np.sqrt(norm ** 2 / inputs.shape[1] + self.config.epsilon)
        return inputs / denominator * self.weight_rows(gamma, slice(None))

    def project(self, data, base):
        name = base + '.weight'
        out_dim = self.checkpoint.gguf.tensors[name].shape[0]
        result = np.empty((len(data), out_dim), dtype=np.float64)
        for offset in range(0, out_dim, 1024):
            rows = slice(offset, offset + 1024)
            result[:, rows] = np.dot(data, self.weight_rows(name, rows).T)
        if base + '.bias' in self.checkpoint.gguf.tensors:
            result += self.weight_rows(base + '.bias', slice(None))
        return result

    def phase(self, x, positions):
        half = self.config.rotary_dim // 2
        frequency = (1.0 / self.config.theta) ** (np.arange(half, dtype=np.float64) / half)
        angle = positions[:, None] * frequency[None, :]
        phasor = np.exp(angle * 1j)[:, None, :]
        pairs = x[..., : 2 * half].reshape(*x.shape[:-1], half, 2)
        rotated = (pairs[..., 0] + 1j * pairs[..., 1]) * phasor
        result = x.copy()
        result[..., : 2 * half : 2] = rotated.real
        result[..., 1 : 2 * half : 2] = rotated.imag
        return result

    def attention(self, q, k, v, positions):
        cfg = self.config
        out = np.empty_like(q)
        for head in range(cfg.heads):
            group = head // (cfg.heads // cfg.kv_heads)
            for row, stop in enumerate(positions + 1):
                weights = k[:stop, group] @ q[row, head] * cfg.attention_scale
                weights = np.exp(weights - weights.max())
                out[row, head] = weights @ v[:stop, group] / weights.sum()
        return out.reshape(len(q), -1)

    def step(self, token_ids):
        cfg = self.config
        tokens = np.asarray(token_ids, dtype=np.int64)
        positions = np.arange(self.length, self.length + len(tokens))
        x = self.weight_rows('token_embd.weight', tokens)
        states = []
        new_cache = []
        for i, previous in enumerate(self.cache):
            root = f'blk.{i}.'
            xn = self.rms(x, root + 'attn_norm.weight')
            q = self.project(xn, root + 'attn_q').reshape(-1, cfg.heads, cfg.head_dim)
            k = self.project(xn, root + 'attn_k').reshape(-1, cfg.kv_heads, cfg.head_dim)
            v = self.project(xn, root + 'attn_v').reshape(-1, cfg.kv_heads, cfg.head_dim)
            q = self.phase(q, positions)
            k = self.phase(k, positions)
            if previous is not None:
                k = np.vstack((previous[0], k))
                v = np.vstack((previous[1], v))
            new_cache.append((k, v))
            x = x + self.project(self.attention(q, k, v, positions), root + 'attn_output')
            xn = self.rms(x, root + 'ffn_norm.weight')
            gate = self.project(xn, root + 'ffn_gate')
            gate = gate * (0.5 + 0.5 * np.tanh(gate * 0.5))
            update = self.project(gate * self.project(xn, root + 'ffn_up'), root + 'ffn_down')
            x = x + update
            states.append(x)
        logits = self.project(self.rms(x, 'output_norm.weight'), self.checkpoint.output_name[:-7])
        self.length += len(tokens)
        self.cache = new_cache
        self.layers = tuple(states)
        return logits
