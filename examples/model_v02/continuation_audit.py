"""Cross-check recorded Mock counters and arrays against the separate CPU replay."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from compiler.v01.graph import require

from .audit import errors
from .replay import write_json


def audit(mock_path, main_cpu, isolated_cpu, earlier=None):
    mock = json.loads((mock_path / 'summary.json').read_text(encoding='utf-8'))
    scope = {'main': main_cpu, 'isolated': isolated_cpu}
    cpu = {request: json.loads((path / 'run.json').read_text(encoding='utf-8')) for request, path in scope.items()}
    require(mock['pass'] and all(run['weights_sha256'] == mock['weights_sha256'] for run in cpu.values()),
            'mismatched model identity or unpassed Mock run')
    indices = dict.fromkeys(scope, 0)
    measured_h2d, measured_d2h, avoided_h2d, avoided_d2h = ([0, 0] for _ in range(4))
    checked_logits = 0
    checked_state_bytes = 0
    numerical = []
    for call in mock['calls']:
        request = call['request']
        target = cpu[request]['calls'][indices[request]]
        indices[request] += 1
        for key in ('past', 'inputs', 'next_token'):
            require(call[key] == target[key], 'CPU and Mock histories differ')
        with np.load(mock_path / call['output']) as captured, np.load(scope[request] / target['archive']) as expected:
            cell = {'request': request, 'past': call['past']}
            for key in ('logits', 'k0', 'v0'):
                actual, reference = captured[key], expected[key]
                cell[key] = errors(actual, reference)
                require(cell[key]['max_abs'] <= 0.005 and cell[key]['relative_l2'] <= 5e-5,
                        f'{request} exceeds separate CPU replay tolerance for {key}')
                if key == 'logits':
                    require(np.array_equal(np.argmax(actual, axis=-1), np.argmax(reference, axis=-1)),
                            'per-row top 1 differed from separate CPU replay')
                    checked_logits += actual.size
                else:
                    raw = actual.tobytes()
                    checked_state_bytes += len(raw)
                    require(sha256(raw).hexdigest() == call['all_layer_state'][key]['sha256'],
                            'diagnostic K/V does not match digest from owner')
            numerical.append(cell)
        m = call['mock']
        require(m['cpu_fallback_dispatches'] == 0, 'unexpected CPU fallback route')
        stage_bytes = sum(move['size'] for move in m['executed_tensor_transfers'] if move['kind'] == 'host-staged')
        require(stage_bytes == m['staging_payload_bytes'], 'host-staged payload does not reconcile')
        for pd in (0, 1):
            uploads = sum(move['size'] for move in m['executed_tensor_transfers'] if move['destination'] == pd)
            downloads = sum(move['size'] for move in m['executed_tensor_transfers'] if move['source'] == pd)
            require(uploads + m['weight_h2d_bytes'][pd] == m['h2d_bytes'][pd] and downloads == m['d2h_bytes'][pd],
                    'actual transfer counters do not reconcile with recorded movement')
            measured_h2d[pd] += m['h2d_bytes'][pd]
            measured_d2h[pd] += m['d2h_bytes'][pd] + call['diagnostic_d2h_bytes'][str(pd)]
            avoided_h2d[pd] += m['retained_avoided_h2d_bytes'][pd]
            avoided_d2h[pd] += m['retained_avoided_d2h_bytes'][pd]
    for final in mock['release']:
        pd = final['pd']
        require(final['allocations'] == final['frees'] and final['live'] == 0
                and final['h2d_bytes'] == measured_h2d[pd] and final['d2h_bytes'] == measured_d2h[pd],
                'final owner counters do not reconcile')
    prior_graph = None
    prior_plans = None
    if earlier is not None:
        prior = json.loads(earlier.read_text(encoding='utf-8'))
        prior_graph = prior['graph_identity']
        prior_plans = [call['mock']['plan_identity'] for call in prior['calls']]
    final_plans = [call['mock']['plan_identity'] for call in mock['calls']]
    return {'schema': 'k2rt.model.mock-continuation-audit/v02', 'pass': True,
            'checked_logits_bytes': int(4 * checked_logits), 'checked_layer0_kv_bytes': checked_state_bytes,
            'actual_h2d_bytes': measured_h2d, 'actual_d2h_with_diagnostic_bytes': measured_d2h,
            'omitted_cache_h2d_bytes': avoided_h2d, 'omitted_cache_d2h_bytes': avoided_d2h,
            'separate_exposed_cpu_graph_comparison': numerical,
            'prior_graph_identity': prior_graph, 'graph_identity': mock['graph_identity'],
            'graph_identity_unchanged': None if prior_graph is None else prior_graph == mock['graph_identity'],
            'prior_plan_identities': prior_plans, 'plan_identities': final_plans,
            'plan_identities_unchanged': None if prior_plans is None else prior_plans == final_plans}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mock', type=Path)
    parser.add_argument('cpu', type=Path)
    parser.add_argument('isolated_cpu', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--earlier-summary', type=Path)
    args = parser.parse_args()
    write_json(args.out, audit(args.mock, args.cpu, args.isolated_cpu, args.earlier_summary))


if __name__ == '__main__':
    main()
