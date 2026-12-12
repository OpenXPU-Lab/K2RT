"""Run CPU prefill/greedy decode and preserve auditable model arrays and plans."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import json
import platform

import numpy as np

from .gguf import sha256_file
from .model import Checkpoint, Decoder


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def replay(args):
    checkpoint = Checkpoint(args.weights)
    digest = sha256_file(args.weights)
    if args.expect_sha256 is not None and digest != args.expect_sha256.lower():
        raise ValueError('checkpoint digest does not match expected identity')
    cfg = checkpoint.config
    args.out.mkdir(exist_ok=False, parents=False)
    fixture = args.fixture or Path(__file__).with_name('minicpm_fixture.json')
    prompt = args.tokens if args.tokens is not None else json.loads(fixture.read_text(encoding='utf-8'))['prompt']
    if (not isinstance(prompt, list) or not prompt or any(type(id_) is not int or not 0 <= id_ < cfg.vocab
                                                          for id_ in prompt)):
        raise ValueError('invalid prompt IDs')
    max_length = len(prompt) + args.new - 1
    if not 0 < max_length <= cfg.context:
        raise ValueError('requested evaluation exceeds checkpoint context')
    chunks = args.chunks or [len(prompt)]
    if any(chunk <= 0 for chunk in chunks) or sum(chunks) != len(prompt):
        raise ValueError('positive chunk sizes must partition the entire prompt')
    forced = None
    if args.force_suffix is not None:
        forced = [int(line) for line in args.force_suffix.read_text(encoding='utf-8').splitlines()]
        if len(forced) < args.new - 1 or not all(0 <= token < cfg.vocab for token in forced):
            raise ValueError('invalid or incomplete teacher-forced suffix')

    if args.oracle:
        from .oracle import Oracle

        decoder = Oracle(checkpoint)
    else:
        decoder = Decoder(checkpoint, expose_layers=True, fuse=not args.no_fuse, max_context=max_length)

    completed = []
    known_plans = set()

    def evaluate(inputs, phase):
        past = decoder.length
        if args.oracle:
            logits = decoder.step(inputs)
            layers = decoder.layers
            metrics = None
        else:
            result = decoder.step(inputs)
            logits, layers, metrics = result.logits, result.layers, result.metrics
            identity = result.plan.identity
            if identity not in known_plans:
                write_json(args.out / f'plan-{identity}.json', result.plan.report())
                known_plans.add(identity)
        name = f'call-{len(completed):02d}.npz'
        np.savez_compressed(args.out / name, logits=logits, layers=np.stack(layers),
                            k0=decoder.cache[0][0], v0=decoder.cache[0][1])
        record = {'archive': name, 'phase': phase, 'past': past, 'inputs': inputs,
                  'next_token': int(np.argmax(logits[-1])), 'metrics': metrics}
        completed.append(record)
        print(f'{phase}: past={past} inputs={len(inputs)} selected={record["next_token"]}', flush=True)
        return record['next_token']

    position = 0
    selected = None
    for width in chunks:
        selected = evaluate(prompt[position:position + width], 'prefill')
        position += width
    greedy = [selected]
    stop = 'token_limit'
    for step in range(args.new - 1):
        next_input = greedy[-1] if forced is None else forced[step]
        if next_input in cfg.end_tokens:
            stop = 'eos'
            break
        greedy.append(evaluate([next_input], 'decode'))
    if greedy[-1] in cfg.end_tokens:
        stop = 'eos'
    write_json(args.out / 'run.json', {
        'schema': 'k2rt.model.cpu.replay/v02',
        'backend': 'direct_float64_oracle' if args.oracle else 'k2rt_graph_cpu_float32',
        'graph_fusion': None if args.oracle else not args.no_fuse,
        'platform': platform.platform(), 'python': platform.python_version(), 'numpy': np.__version__,
        'weights_sha256': digest, 'weight_bytes': args.weights.stat().st_size,
        'tensor_count': len(checkpoint.gguf.tensors), 'config': asdict(cfg),
        'prompt': prompt, 'prefill_chunks': chunks, 'forced': forced,
        'greedy': greedy, 'stop': stop, 'calls': completed, 'final_cache_tokens': decoder.length,
    })
    if not args.oracle:
        last_prefill = next(row for row in reversed(completed) if row['phase'] == 'prefill')
        with np.load(args.out / last_prefill['archive']) as out:
            keys = out['k0'].astype('<f4', copy=False)
            values = out['v0'].astype('<f4', copy=False)
            rows = np.stack((keys, values), axis=1)
            rows.tofile(args.out / 'prefill-layer0-kv.f32')
        write_json(args.out / 'prefill-layer0-kv.json', {
            'archive': 'prefill-layer0-kv.f32', 'shape': list(rows.shape),
            'layout': ['position', 'key_then_value', 'kv_head', 'head_dim'], 'dtype': 'le-f32',
            'token_ids': prompt, 'positions': list(range(len(prompt))), 'weights_sha256': digest,
            'sha256': sha256_file(args.out / 'prefill-layer0-kv.f32'),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('out', type=Path)
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument('--fixture', type=Path)
    prompt.add_argument('--tokens', type=int, nargs='+')
    parser.add_argument('--expect-sha256')
    parser.add_argument('--new', type=int, default=6)
    parser.add_argument('--chunks', type=int, nargs='+')
    parser.add_argument('--force-suffix', type=Path)
    parser.add_argument('--oracle', action='store_true')
    parser.add_argument('--no-fuse', action='store_true')
    args = parser.parse_args()
    if args.new < 1:
        parser.error('new must be at least one')
    replay(args)


if __name__ == '__main__':
    main()
