"""Replay FP32 versus dynamic Q8_0 activations on the captured L0 K/V projections."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .audit import errors
from .gguf import sha256_file
from .model import Checkpoint
from .oracle import Oracle
from .replay import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('reference_step', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cfg_source = Checkpoint(args.weights)
    config = cfg_source.config
    oracle = Oracle(cfg_source)
    rows = np.fromfile(args.reference_step / 'attn_norm-0.f32', dtype='<f4').reshape(-1, config.hidden)
    block = rows.reshape(len(rows), -1, 32)
    peak = np.abs(block).max(axis=-1, keepdims=True)
    scale = (peak / np.float32(127.0)).astype(np.float16).astype(np.float32)
    inverse = np.divide(np.float32(127.0), peak, out=np.zeros_like(peak), where=peak > 0)
    q8 = (np.rint(block * inverse).astype(np.int8) * scale).reshape(rows.shape)
    results = {}
    for projection, capture in (('k', 'K_projection-0.f32'), ('v', 'Vcur-0.f32')):
        w = oracle.weight_rows(f'blk.0.attn_{projection}.weight', slice(None))
        expected = np.fromfile(args.reference_step / capture, dtype='<f4').reshape(len(rows), -1)
        fp = rows.astype(np.float64) @ w.T
        quant = q8.astype(np.float64) @ w.T
        results[projection + '_projection'] = {
            'f32_activations': errors(fp, expected), 'q8_activations': errors(quant, expected),
        }
        if projection == 'k':
            shape = (len(rows), config.kv_heads, config.head_dim)
            positions = np.arange(len(rows))
            post = np.fromfile(args.reference_step / 'Kcur-0.f32', dtype='<f4').reshape(shape)
            results['k_after_rope'] = {
                'f32_activations': errors(oracle.phase(fp.reshape(shape), positions), post),
                'q8_activations': errors(oracle.phase(quant.reshape(shape), positions), post),
            }
    write_json(args.out, {
        'schema': 'k2rt.model.q8.differential/v02', 'weights_sha256': sha256_file(args.weights),
        'rows': len(rows), 'input': 'captured weighted RMSNorm result from upstream CPU',
        'scope': 'input quantization intervention at L0 K/V, FP64 accumulator in both arms',
        'results': results,
    })


if __name__ == '__main__':
    main()
