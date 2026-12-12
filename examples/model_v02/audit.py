"""Compare K2RT FP32, direct FP64, and llama.cpp CPU traces over identical histories."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from .replay import write_json


@dataclass(frozen=True)
class Trace:
    weights: str
    input_ids: list[int]
    greedy: list[int]
    logits: np.ndarray
    layers: np.ndarray
    keys: np.ndarray
    values: np.ndarray


def load_replay(path: Path):
    run = json.loads((path / 'run.json').read_text(encoding='utf-8'))
    ids, logits, layers = [], [], []
    cfg = run['config']
    for i, call in enumerate(run['calls']):
        if call['past'] != len(ids) or call['archive'] != f'call-{i:02d}.npz':
            raise ValueError('replay trace position or archive is inconsistent')
        ids.extend(call['inputs'])
        width = len(call['inputs'])
        with np.load(path / call['archive']) as archive:
            output_logits, output_layers = archive['logits'], archive['layers']
            keys, values = archive['k0'], archive['v0']
        if (output_logits.shape != (width, cfg['vocab'])
                or output_layers.shape != (cfg['layers'], width, cfg['hidden'])
                or keys.shape != (len(ids), cfg['kv_heads'], cfg['head_dim']) or keys.shape != values.shape
                or call['next_token'] != int(np.argmax(output_logits[-1]))):
            raise ValueError(f'inconsistent replay tensors in {call["archive"]}')
        logits.append(output_logits)
        layers.append(output_layers)
    if ids[:len(run['prompt'])] != run['prompt'] or len(ids) != run['final_cache_tokens']:
        raise ValueError('replay prompt or cache position does not reconcile')
    return Trace(run['weights_sha256'], ids, run['greedy'], np.concatenate(logits),
                 np.concatenate(layers, axis=1), keys, values)


def load_llama(path: Path, weight_sha: str, layers: int, width: int, kv_heads: int, head_dim: int):
    def read(file, shape):
        tensor = np.fromfile(file, dtype='<f4')
        return tensor.reshape(shape)

    ids, logits, all_layers, keys, values = [], [], [], [], []
    greedy = [int(line) for line in (path / 'generated.txt').read_text().splitlines()]
    prompt = [int(line) for line in (path / 'prompt.txt').read_text().splitlines()]
    for expected, line in enumerate((path / 'steps.tsv').read_text().splitlines()):
        index, past, count, vocab, *tokens = map(int, line.split())
        if index != expected or past != len(ids) or len(tokens) != count:
            raise ValueError('llama.cpp trace positions do not reconcile')
        ids.extend(tokens)
        scope = path / f'step-{index}'
        shapes = {}
        for entry in (scope / 'tensors.tsv').read_text().splitlines():
            name, *axes = entry.split('\t')
            if name in shapes:
                raise ValueError('duplicate name in llama.cpp tensor trace')
            shapes[name] = tuple(map(int, axes))
        if shapes.get('Kcur-0') != (head_dim, kv_heads, count, 1):
            raise ValueError('llama.cpp K observation is missing RoPE head layout')
        if shapes.get('Vcur-0') not in ((head_dim * kv_heads, count, 1, 1), (head_dim, kv_heads, count, 1)):
            raise ValueError('llama.cpp V observation has incompatible shape')
        logits.append(read(scope / 'logits.f32', (count, vocab)))
        if int(np.argmax(logits[-1][-1])) != greedy[expected]:
            raise ValueError('llama.cpp generated IDs disagree with captured logits')
        all_layers.append(np.stack([read(scope / f'l_out-{layer}.f32', (count, width))
                                    for layer in range(layers)]))
        keys.append(read(scope / 'Kcur-0.f32', (count, kv_heads, head_dim)))
        values.append(read(scope / 'Vcur-0.f32', (count, kv_heads, head_dim)))
    if ids[:len(prompt)] != prompt or len(logits) != len(greedy):
        raise ValueError('llama.cpp prompt or generation count does not reconcile')
    return Trace(weight_sha, ids, greedy, np.concatenate(logits), np.concatenate(all_layers, axis=1),
                 np.concatenate(keys), np.concatenate(values))


def errors(actual, expected):
    if actual.shape != expected.shape or not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise ValueError('non-finite or inconsistent tensor difference')
    delta = np.subtract(actual, expected, dtype=np.float64)
    reference_norm = np.linalg.norm(expected.astype(np.float64, copy=False).ravel())
    delta_norm = np.linalg.norm(delta.ravel())
    return {'values': actual.size, 'max_abs': float(np.max(np.abs(delta))),
            'rmse': float(delta_norm / np.sqrt(delta.size)),
            'relative_l2': float(delta_norm / max(reference_norm, 1e-30))}


def prefix_match(left, right):
    return next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]), min(len(left), len(right)))


def compare(actual: Trace, expected: Trace, top_k=5):
    if actual.weights != expected.weights:
        raise ValueError('different weight identities in differential')
    common = prefix_match(actual.input_ids, expected.input_ids)
    if not common:
        raise ValueError('no comparable positions')
    difference = errors(actual.logits[:common], expected.logits[:common])
    per_layer = []
    for i, (left, right) in enumerate(zip(actual.layers, expected.layers, strict=True)):
        per_layer.append({'layer': i, **errors(left[:common], right[:common])})
    ranks = []
    for i in range(common):
        candidate_rank = np.argsort(-actual.logits[i], kind='stable')[:top_k]
        reference_rank = np.argsort(-expected.logits[i], kind='stable')[:top_k]
        ranks.append({
            'position': i, 'input_token': actual.input_ids[i],
            'actual_topk': candidate_rank.tolist(), 'reference_topk': reference_rank.tolist(),
            'intersection': len(set(candidate_rank) & set(reference_rank)),
            'error': errors(actual.logits[i], expected.logits[i]),
        })
    return {
        'same_history_positions': common,
        'input_positions': [len(actual.input_ids), len(expected.input_ids)],
        'greedy_match_prefix': prefix_match(actual.greedy, expected.greedy),
        'greedy_ids': [actual.greedy, expected.greedy],
        'top1_equal_positions': sum(r['actual_topk'][0] == r['reference_topk'][0] for r in ranks),
        'ordered_topk_equal_positions': sum(r['actual_topk'] == r['reference_topk'] for r in ranks),
        'topk': top_k,
        'logits': difference,
        'layerwise': per_layer,
        'positions': ranks,
        'layer0_key': errors(actual.keys[:common], expected.keys[:common]),
        'layer0_value': errors(actual.values[:common], expected.values[:common]),
    }


def precision_gate(result):
    same_history = result['same_history_positions']
    greedy = result['greedy_ids']
    return (result['input_positions'] == [same_history, same_history]
            and result['top1_equal_positions'] == same_history and greedy[0] == greedy[1]
            and result['logits']['max_abs'] <= 0.005 and result['logits']['relative_l2'] <= 5e-5
            and max(layer['relative_l2'] for layer in result['layerwise']) <= 8e-5
            and max(result[name]['relative_l2'] for name in ('layer0_key', 'layer0_value')) <= 8e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('oracle', type=Path)
    parser.add_argument('llama', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--llama-identity', type=Path, required=True)
    parser.add_argument('--chunked', type=Path)
    parser.add_argument('--unfused', type=Path)
    args = parser.parse_args()
    candidate, oracle = load_replay(args.candidate), load_replay(args.oracle)
    llama_weights = args.llama_identity.read_text().splitlines()[0].split()[0]
    llama = load_llama(args.llama, llama_weights, candidate.layers.shape[0], candidate.layers.shape[2],
                       candidate.keys.shape[1], candidate.keys.shape[2])
    direct = compare(candidate, oracle)
    upstream = compare(candidate, llama)
    gates = {
        'float64_precision_pass': precision_gate(direct),
        'llama_cpp_natural_greedy_pass': upstream['greedy_ids'][0] == upstream['greedy_ids'][1],
    }
    report = {
        'schema': 'k2rt.model.differential/v02', 'weights_sha256': candidate.weights,
        'gates': gates, 'float64_stored_weight_math': direct, 'upstream_llama_cpp_cpu': upstream,
        'precision_limits': {'logits_max_abs': 0.005, 'logits_relative_l2': 5e-5,
                             'layers_relative_l2': 8e-5, 'layer0_kv_relative_l2': 8e-5},
    }
    for name, path in (('chunked', args.chunked), ('unfused', args.unfused)):
        if path is not None:
            diff = compare(candidate, load_replay(path))
            gates[name + '_precision_pass'] = precision_gate(diff)
            report[name] = diff
    write_json(args.out, report)
    print(json.dumps(gates, indent=2))
    if not all(gates.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
