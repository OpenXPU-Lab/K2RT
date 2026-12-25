"""Independent, dependency-free verifier for the built-in FC workload."""
import hashlib
import json
import struct
import sys
from functools import lru_cache
from pathlib import Path

SHAPES = {"small": (32, 128, 128), "medium": (128, 1024, 1024)}
CALLS = {"audit": 0, "single": 1, "run": 4}


def require(ok, field):
    if not ok:
        raise ValueError(field)


@lru_cache(None)
def reference(profile):
    m, n, k = SHAPES[profile]
    # The fixture repeats every 29 input rows and 31 weight rows.
    x = [[((i+3)*(j % 64+5)+j % 13) % 25-12 for j in range(k)] for i in range(29)]
    w = [[((o+7)*(j % 64+11)+j % 17) % 23-11 for j in range(k)] for o in range(31)]
    rows = []
    for row in x:
        values = [sum(a*b for a, b in zip(row, weight)) for weight in w]
        rows.append(struct.pack('<%df' % n, *(values[o % 31] for o in range(n))))
    return rows


def expected(mode, pd, profile):
    require(mode in CALLS and pd in (0, 1) and profile in SHAPES, 'arguments')
    hashes = hashlib.sha256()
    for r in range(CALLS[mode]):
        for i in range(SHAPES[profile][0]):
            hashes.update(reference(profile)[(i+7*r+11*pd) % 29])
    return hashes.hexdigest()


def unique(items):
    result = dict(items)
    require(len(items) == len(result), 'duplicate key')
    return result


def verify(folder, mode, pd, profile):
    folder = Path(folder)
    require(hashlib.sha256((folder/'y.bin').read_bytes()).hexdigest() == expected(mode, pd, profile), 'output')
    receipt = json.loads((folder/'receipt.json').read_text(encoding='utf-8'), object_pairs_hook=unique)
    m, n, k = SHAPES[profile]
    calls = CALLS[mode]
    count = max(1, calls)
    w, x, y = n*k+512, m*k+512, 4*m*n+512
    pinned = w+2*576
    fields = dict(mode=mode, profile=profile, custom=0, pd=pd, pci=256, model=0, m=m, n=n, k=k,
                  capacity=4 << 20, peak_bytes=pinned+x+y+576, pinned_bytes=pinned, backing_allocs=1,
                  consumed=1, release_error=0, allocated_mask=0, serial=3+9*count+calls, guard_checks=12*count)
    require(set(receipt) == set(fields) | {'pid', 'stream', 'generation', 'rounds'}, 'receipt schema')
    for key, val in fields.items():
        require(type(receipt[key]) is type(val) and receipt[key] == val, key)
    for key in ('pid', 'stream', 'generation'):
        require(type(receipt[key]) is int and 0 < receipt[key] < 2**64, key)
    require(type(receipt['rounds']) is list and len(receipt['rounds']) == count, 'round count')
    for i, row in enumerate(receipt['rounds']):
        values = dict(requests=6*(i+1), reused=6*i, resident_hits=3*i,
                      h2d_bytes=w+1056+(i+1)*(x+y+528), d2h_bytes=(i+1)*(x+y+w+1584))
        require(set(row) == set(values) | {'compute_wait_ns'}, 'round schema')
        require(all(type(v) is int for v in row.values()), 'round integer')
        require(all(row[key] == val for key, val in values.items()), 'counters')
        require(row['compute_wait_ns'] > 0 if calls else row['compute_wait_ns'] == 0, 'time')
    return receipt


if __name__ == '__main__':
    if sys.argv[1:] == ['--hashes']:
        print(json.dumps({f'{mode}-{pd}-{profile}': expected(mode, pd, profile)
                          for mode in CALLS for pd in range(2) for profile in SHAPES}, indent=2))
    else:
        folder, mode, pd, profile = sys.argv[1:]
        print(json.dumps(verify(folder, mode, int(pd), profile), sort_keys=True))
