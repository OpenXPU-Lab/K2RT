#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute MAIN42 aggregates without access to a model, SDK or device."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def check(condition, field):
    if not condition:
        raise ValueError(field)


def measure(name, events):
    rows = list(events)
    prefill = sum(row['computed_prompt_tokens'] for row in rows)
    intervals = sum(row['tpot_intervals'] for row in rows)
    times = sorted(t for row in rows for t in row['content_interval_ns'])
    pp_ms = sum(row['prefill_ms'] for row in rows)
    tg_ms = sum(row['decode_ms'] for row in rows)
    for row in rows:
        check(row['computed_prompt_tokens'] + row['reused_prompt_tokens'] == row['prompt_tokens'], name)
        check(row['tpot_intervals'] == row['sampled_tokens'] - 1, name)
        check(len(row['content_interval_ns']) == max(0, row['content_tokens'] - 1), name)
        check(row['wall_ms'] >= row['ttft_ms'] > 0, name)
    return dict(requests=len(rows), evaluated=prefill, intervals=intervals,
                pp_tps=prefill * 1000 / pp_ms if pp_ms else None,
                decode_tps=intervals * 1000 / tg_ms if tg_ms else None,
                tpot_ms=tg_ms / intervals if intervals else None,
                content_interval_p50_ms=median(times) / 1e6 if times else None,
                content_interval_p95_ms=times[math.ceil(.95 * len(times))-1] / 1e6 if times else None,
                median_ttft_ms=median(row['ttft_ms'] for row in rows))


def main():
    body = (HERE / 'results42.json').read_bytes()
    check(hashlib.sha256(body).hexdigest() == (HERE / 'results42.sha256').read_text().strip(), 'ledger digest')
    data = json.loads(body)
    for name in ('moe24', 'moe25', 'dense05'):
        study = data[name]
        phases = study['diagnostic_medians_ns']
        total = sum(phases.values())
        check(total > 0 and study['reads'] > 0, name)
        costs = {k: median(x)/1e6 for k, x in study['hot_ns'].items()}
        if name in ('moe24', 'moe25'):
            check(study['contracts']['a'] == study['contracts']['b'], name)
            a, b = (study['hot_ns'][k] for k in 'ab')
            check(len(a) == len(b) == 6 and all(x > y > 0 for x, y in zip(a, b)), name)
        print(name, 'hot ms', costs, 'diagnostic fractions',
              {k: round(x/total, 5) for k, x in phases.items()})
    for name, study in data.items():
        if not name.startswith('m42'):
            continue
        rows = study['top8_rows']
        check(sum(layer['rows'] for layer in study['layers'].values()) == rows, 'layer counts')
        hits = study['cache_hits']
        limit = 8 * (rows - len(study['layers'])) if name == 'm42e' else 0
        check(type(hits) is int and 0 <= hits <= limit, 'cache occupancy')
        check(study['submissions'] == rows * 52 - 2 * hits, 'launch count')
        check(study['waits'] == sum(layer['rows'] * (1 if key in ('3', '28', '37') else 4)
                                    for key, layer in study['layers'].items()), 'wait count')
        check(len(study['queues']) == 2 and all(len(q) == 8 and min(q) >= 0 for q in study['queues']), 'queues')
        check(sum(map(sum, study['queues'])) == study['submissions'], 'physical counters')
        cases = study['cases']
        result = measure(name, cases.values())
        for k, original in [('pp_tps', 'prefill'), ('decode_tps', 'decode')]:
            check(math.isclose(result[k], study['rates'][original]), name)
        print(name, 'all', result)
        for suite in sorted({k.split('/')[0] for k in cases if '/' in k}):
            print(name, suite, measure(suite, (x for k, x in cases.items() if k.startswith(suite+'/'))))
    if 'm42e' in data:
        a, b = data['m42d'], data['m42e']
        for key in ('threads', 'context', 'prefix'):
            check(a[key] == b[key], key)
        common = sorted(b['cases'])
        check(len(common) == 11 and set(common) <= a['cases'].keys(), 'matched suite')
        for key in ('prompt_tokens', 'computed_prompt_tokens', 'reused_prompt_tokens',
                    'sampled_tokens', 'tokens_sha256'):
            check(all(a['cases'][k][key] == b['cases'][k][key] for k in common), key)
        for name, run in [('recovery', a), ('weight reuse', b)]:
            events = [run['cases'][k] for k in common]
            print('matched', name, measure(name, events), 'wall seconds',
                  sum(x['wall_ms'] for x in events) / 1000)


if __name__ == '__main__':
    main()
