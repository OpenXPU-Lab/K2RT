# SPDX-License-Identifier: Apache-2.0
"""Read the MAIN42 aggregate CPU diagnostics, scoped to CPU graph splits."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


PREFIXES = ('K2RT41_CPU', 'K2RT42_STEP', 'K2RT42_OPS', 'K2RT42_EMBED', 'K2RT42_ROUTES')


def fields(line):
    for prefix in PREFIXES:
        _, sep, data = line.partition(prefix + ' ')
        if sep:
            values = dict(fragment.split('=', 1) for fragment in data.split())
            return prefix, values
    return None, {}


def read_profile(lines):
    graphs, steps = {}, {}
    active = set()
    required = {'nodes', 'cpu_ops', 'routed_cpu', 'routed_cpu_rows', 'routed_abi', 'samples', 'threads'}
    for line in lines:
        kind, record = fields(line)
        if not kind:
            continue
        if kind == 'K2RT42_STEP':
            step = int(record.pop('step'))
            event = record.pop('event')
            if event == 'begin' and step not in steps:
                steps[step] = dict(begin={name: int(value) for name, value in record.items()}, cpu_graphs=[])
                active.add(step)
            elif event == 'end' and step in active:
                steps[step]['end'] = {name: int(value) for name, value in record.items()}
                active.remove(step)
            else:
                raise ValueError(f'inconsistent graph step event {step} {event}')
            continue
        graph = int(record.pop('graph'))
        if kind == 'K2RT41_CPU':
            if required != record.keys() or graph in graphs:
                raise ValueError('expected one aggregate CPU record per graph; legacy per-node logs are unsupported')
            steps_in_scope = sorted(active)
            graphs[graph] = dict(summary={name: int(value) for name, value in record.items()},
                                 step_candidates=steps_in_scope, ops=[], embeddings={}, routes={})
            if len(steps_in_scope) == 1:
                steps[steps_in_scope[0]]['cpu_graphs'].append(graph)
        elif graph not in graphs:
            raise ValueError(f'missing CPU graph header for {graph}')
        elif kind == 'K2RT42_OPS':
            op = record.pop('op')
            graphs[graph]['ops'].append(dict(op=op, **{name: int(value) for name, value in record.items()}))
        elif kind == 'K2RT42_EMBED':
            table = record.pop('kind')
            if table in graphs[graph]['embeddings']:
                raise ValueError(f'duplicate {table} embedding bucket')
            graphs[graph]['embeddings'][table] = {name: int(value) for name, value in record.items()}
        elif kind == 'K2RT42_ROUTES':
            layer = int(record.pop('layer'))
            values = record.pop('hits')
            pairs = [tuple(map(int, pair.split(':', 1))) for pair in values.split(',') if pair]
            hits = dict(pairs)
            rows = int(record['rows'])
            if layer in graphs[graph]['routes'] or len(pairs) != len(hits) or not 0 <= layer < 40 or rows < 0 or any(
                key < 0 or key >= 256 or count <= 0 or count > rows for key, count in hits.items()
            ) or sum(hits.values()) != 8 * rows:
                raise ValueError(f'inconsistent routes for graph {graph} layer {layer}')
            full_m4 = sum(count // 4 for count in hits.values())
            graphs[graph]['routes'][layer] = dict(rows=rows, rejected=int(record['rejected']), hits=hits,
                                                 complete_m4=full_m4, remainder_m1=8 * rows - 4 * full_m4)
    if not graphs:
        raise ValueError('no MAIN42 CPU graph records')
    for graph, entry in graphs.items():
        ops = entry['ops']
        if len({(op['layer'], op['op']) for op in ops}) != len(ops):
            raise ValueError(f'duplicate operation bucket for graph {graph}')
        if sum(op['count'] for op in ops) != entry['summary']['samples']:
            raise ValueError(f'incomplete operation profile for graph {graph}')
        entry['measured_op_wall_us'] = sum(op['wall_us'] for op in ops)
    return graphs, steps


def summarize(graphs):
    tables = defaultdict(list)
    totals = defaultdict(lambda: dict(graphs=0, count=0, fused=0, wall_us=0))
    for graph, data in graphs.items():
        for entry in data['ops']:
            total = totals[entry['layer'], entry['op']]
            total['graphs'] += 1
            for key in ('count', 'fused', 'wall_us'):
                total[key] += entry[key]
        for table, stat in data['embeddings'].items():
            tables[table].append({'graph': graph, **stat})
    return dict(
        op_totals=sorted((dict(layer=layer, op=op, **values) for (layer, op), values in totals.items()),
                         key=lambda row: (-row['wall_us'], row['layer'], row['op'])),
        embedding_samples={table: sorted(values, key=lambda entry: -entry['wall_us']) for table, values in tables.items()},
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    with args.log.open(encoding='utf-8', errors='replace') as stream:
        graphs, steps = read_profile(stream)
    print(json.dumps(dict(schema='k2rt.main42.profile.v1', graphs=graphs, steps=steps, **summarize(graphs)), indent=2))
