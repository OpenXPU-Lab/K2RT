"""Offline replay. Validate the complete receipt before deriving any metrics."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tests/conformance'))
from replay import fixture, require, sha
from fleet_cases import bindings

STAGES = {'audit': 0, 'single': 1, 'full': 128}
WARMUP = 16


def unique(items):
    result = dict(items)
    require(len(items) == len(result), 'duplicate JSON field')
    return result


def uint(n):
    return type(n) is int and 0 <= n < 2**64


def split(start, end, spans):
    require(type(spans) is list and len(spans) == 12, 'expected two groups of six SDK calls')
    cursor, elapsed = start, 0
    for i, span in enumerate(spans):
        require(type(span) is list and len(span) == 3 and all(map(uint, span)), 'SDK schema')
        kind, begin, finish = span
        require(kind == 1+i%6 and cursor <= begin <= finish <= end, 'SDK ordering or nesting')
        cursor = finish
        elapsed += finish-begin
    return elapsed, end-start-elapsed


def quantiles(values):
    data = sorted(values)
    n = len(data)
    require(n > 0, 'empty distribution')
    return dict(n=n, total_ns=sum(data), p50_ns=data[(n-1)//2],
                p95_ns=data[(95*n-1)//100], max_ns=data[-1])


def assess(rows, calibration):
    groups = {k: [] for k in ('submit_plain','submit_traced','sdk','runtime_extra',
                              'sdk_check','sdk_config','sdk_set','sdk_launch',
                              'wait_plain','wait_traced','plain_through_wait','traced_through_wait')}
    for row in rows[WARMUP:]:
        traced = bool(row['sdk'])
        kind = 'traced' if traced else 'plain'
        groups['submit_'+kind].append(row['end']-row['start'])
        groups['wait_'+kind].append(row['waited']-row['end'])
        groups[kind+'_through_wait'].append(row['waited']-row['start'])
        if traced:
            sdk, extra = split(row['start'], row['end'], row['sdk'])
            groups['sdk'].append(sdk)
            groups['runtime_extra'].append(extra)
            for tag, ops in (('check',(1,)), ('config',(2,)), ('set',(3,4,5)), ('launch',(6,))):
                groups['sdk_'+tag].append(sum(b-a for op,a,b in row['sdk'] if op in ops))
    require(all(len(v) == 56 for v in groups.values()), 'ABBA coverage')
    result = {key: quantiles(value) for key, value in groups.items()}
    result['clock_pair'] = quantiles(calibration)
    result['warmup_graphs'] = WARMUP
    result['observed_p95'] = {}
    for name in ('submit_plain','runtime_extra'):
        stats = result[name]
        p95 = stats['p95_ns']
        result['observed_p95'][name] = dict(per_graph_le_1000ns=p95 <= 1000,
                                           per_graph_le_500ns=p95 <= 500,
                                           physical_launches=2*stats['n'],
                                           amortized_p50_ns=stats['p50_ns']/2,
                                           amortized_p95_ns=p95/2)
    return result


def verify(folder, stage):
    folder = Path(folder)
    n = STAGES[stage]
    reference = b''.join(fixture(ROOT/'examples/digits/fixture/test-0000'))
    data = (folder/'outputs.bin').read_bytes()
    require(data == reference*n, 'intermediate or logits')
    bindings(folder/'stderr.log', 1)
    require((folder/'stdout.log').read_text().splitlines() ==
            [f'PASS submit pd=1 graphs={n} launches={2*n} waits={n} allocations=7 frees=7'], 'status')
    doc = json.loads((folder/'receipt.json').read_bytes(), object_pairs_hook=unique)
    expected = dict(clock='CLOCK_MONOTONIC',pd=1,serial=3+5*max(n,1)+n,consumed=1,failed=0,
                    channel=0,release_mask=0,allocated_mask=0,uploaded_mask=0,primary=0,
                    allocations=7,frees=7,launches=2*n,waits=n,upload_waits=1,h2d_bytes=8000,
                    d2h_bytes=896+7104*max(n,1),guards=10*max(n,1))
    require(set(doc) == set(expected) | {'pid','stream','generation','rows','calibration'}, 'schema')
    for key, value in expected.items():
        require(type(doc[key]) is type(value) and doc[key] == value, key)
    for key in ('pid','stream','generation'):
        require(uint(doc[key]) and doc[key] > 0, key)
    rows, calibration = doc.pop('rows'), doc.pop('calibration')
    require(type(rows) is list and len(rows) == n, 'complete graph count')
    require(type(calibration) is list and len(calibration) == 256 and
            all(map(uint, calibration)), 'clock baseline')
    last = 0
    keys = {'index','serial','through','start','end','waited','done','setup_launch','sdk_wait'}
    for i, r in enumerate(rows):
        require(set(r) == keys | {'sdk'} and all(uint(r[k]) for k in keys), 'sample schema')
        require(r['index'] == i and r['serial'] == 4+i*6 and r['through'] == 2, 'ticket')
        require(last < r['start'] < r['end'] < r['waited'] < r['done'], 'sample ordering')
        require(0 < r['setup_launch'] <= r['end']-r['start'] and
                0 < r['sdk_wait'] <= r['waited']-r['end'], 'backend counter bounds')
        if n == 1 or i % 4 in (1, 2):
            split(r['start'], r['end'], r['sdk'])
            # The backend timer includes setup through asynchronous launch, including
            # intervening bookkeeping. It excludes both identity checks and is not deducted.
            lower = sum(r['sdk'][j+4][2]-r['sdk'][j][1] for j in (1,7))
            upper = r['sdk'][6][1]-r['sdk'][0][2]+r['end']-r['sdk'][6][2]
            require(lower <= r['setup_launch'] <= upper, 'backend timer containment')
        else:
            require(r['sdk'] == [], 'unexpected nested probe')
        last = r['done']
    doc.update(stage=stage, graphs=n, output_sha256=sha(data),
               receipt_sha256=sha((folder/'receipt.json').read_bytes()))
    if stage == 'full':
        doc['timing'] = assess(rows, calibration)
    return doc


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2))
