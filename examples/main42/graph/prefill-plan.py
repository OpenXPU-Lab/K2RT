# SPDX-License-Identifier: Apache-2.0
"""Plan stable expert row packing within one microbatch. This never submits work."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def plan(routes, quant, arithmetic, stage, shape):
    if quant not in ('iq2_s', 'iq3_s', 'iq3_xxs') or arithmetic not in ('raw_f32_ordered', 'q8_k'):
        raise ValueError('unsupported weight or arithmetic contract')
    if stage not in ('gate_up', 'down') or tuple(shape) != ((2048, 1024) if stage == 'gate_up' else (512, 2048)):
        raise ValueError('unsupported projection geometry')
    if not isinstance(routes, list) or not 1 <= len(routes) <= 4096:
        raise ValueError('expected 1–4096 route rows from one microbatch and layer')
    by_expert = defaultdict(list)
    for row, ids in enumerate(routes):
        if not isinstance(ids, list) or len(ids) != 8 or any(type(i) is not int or not 0 <= i < 256 for i in ids):
            raise ValueError(f'invalid Top8 IDs in row {row}')
        if len(set(ids)) != 8:
            raise ValueError(f'duplicate Top8 ID in row {row}')
        for slot, expert in enumerate(ids):
            by_expert[expert].append(dict(row=row, slot=slot))

    # MOE03 verified true M4 for original compressed IQ2_S and IQ3_S Down
    # with ordered FP32. MAIN42 Q8_K and mixed layers must use existing M1.
    supported_m4 = (stage == 'down' and arithmetic == 'raw_f32_ordered' and quant in ('iq2_s', 'iq3_s'))
    candidate_m4 = sum(len(points) // 4 for points in by_expert.values())
    groups = []
    for expert, points in sorted(by_expert.items()):
        origin = 0
        if supported_m4:
            for offset in range(0, len(points) - 3, 4):
                groups.append(dict(expert=expert, rows=4, scatter=points[offset:offset + 4]))
                origin = offset + 4
        for point in points[origin:]:
            groups.append(dict(expert=expert, rows=1, scatter=[point]))
    result = dict(schema='k2rt.main42.prefill-plan.v1', quant=quant, arithmetic=arithmetic, stage=stage, k=shape[0],
                  n=shape[1], rows=len(routes), m4_component_supported=supported_m4,
                  theoretical_m4_groups=candidate_m4, theoretical_m1_tail=8 * len(routes) - 4 * candidate_m4,
                  groups=groups, ordered_combine_slots=list(range(8)))
    if supported_m4:
        allocation_rows = max(group['rows'] for group in groups)
        result['raw_down_view'] = dict(dtype='f32', order='row_major', alignment_bytes=256,
                                       x_row_stride_bytes=4 * shape[0], y_row_stride_bytes=4 * shape[1],
                                       peak_x_bytes=4 * allocation_rows * shape[0],
                                       peak_y_bytes=4 * allocation_rows * shape[1])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('routes', type=Path, help='JSON array of one layer\'s ordered Top8 rows')
    parser.add_argument('--quant', required=True, choices=('iq2_s', 'iq3_s', 'iq3_xxs'))
    parser.add_argument('--arithmetic', required=True, choices=('raw_f32_ordered', 'q8_k'))
    parser.add_argument('--stage', required=True, choices=('gate_up', 'down'))
    parser.add_argument('--shape', required=True, nargs=2, type=int, metavar=('K', 'N'))
    args = parser.parse_args()
    if args.routes.stat().st_size > 1 << 20:
        raise ValueError('routes input exceeds 1 MiB')
    routes = json.loads(args.routes.read_bytes())
    print(json.dumps(plan(routes, args.quant, args.arithmetic, args.stage, args.shape), indent=2))
