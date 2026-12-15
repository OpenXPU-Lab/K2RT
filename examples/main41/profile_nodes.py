"""Analyze thread-zero wall time for node groups, keeping fused ops and custom callbacks separate."""
import collections
import json
from pathlib import Path
import re
import sys


def analyze(path):
    head = re.compile(r'K2RT41_CPU graph=(\d+) nodes=\d+ .*samples=(\d+) threads=(\d+)')
    row = re.compile(r'K2RT41_CPU graph=(\d+) node=(\d+) op=(.*?) name=(.*?) fused=(\d+) wall_us=(\d+)')
    groups = {}
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.startswith('K2RT41_CPU '):
            continue
        h = head.fullmatch(line)
        if h and h[1] not in groups:
            groups[h[1]] = (int(h[2]), {})
            continue
        r = row.fullmatch(line)
        if not r or r[1] not in groups or r[2] in groups[r[1]][1]:
            raise ValueError(line)
        groups[r[1]][1][r[2]] = (r[3], r[4], int(r[5]), int(r[6]))
    if not groups:
        raise ValueError('missing timing log')
    report = {}
    for gid, (count, samples) in groups.items():
        if not count or count != len(samples):
            raise ValueError(f'graph {gid}: missing timing rows')
        sums = collections.Counter()
        names = collections.Counter()
        for op, name, fused, us in samples.values():
            key = op + (f' +{fused}' if fused else '')
            sums[key] += us
            names[key + ' ' + re.sub(r'-[0-9]+$', '', name)] += us
        report[gid] = dict(samples=count, wall_us=sum(sums.values()), by_op_us=dict(sums.most_common()),
                           by_name_us=dict(names.most_common()))
    return report


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
