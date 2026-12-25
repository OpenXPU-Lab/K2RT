"""Verify the FC contender against an independently verified cap-0 receipt."""
import csv
import json
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def assess(folder, cap, *, simulated=False):
    with (Path(folder)/'contention.csv').open(encoding='ascii', newline='') as f:
        rows = list(csv.DictReader(f, strict=True))
    require(len(rows) == 2 and cap['stage'] == 0 and len(cap['owners']) == 2, 'two PDs')
    times = 'begin end load_begin load_end audit_begin audit_end done'.split()
    pids = {o['pid'] for o in cap['owners']}
    filled = [o['filled_ns'] for o in cap['owners']]
    for pd, (row, owner) in enumerate(zip(rows, cap['owners'])):
        require(row.pop('bdf') == cap['bdf'] == '0000:01:00.0', 'BDF')
        x = {k:int(v) for k,v in row.items()}
        expected = dict(pd=pd, busy=-3, no_receipt=-1, allocations=1, capacity=40192,
                        load_h2d=17952, audit_h2d=22032, audit_d2h=39984, guards=12,
                        launches=0, close=0)
        require(all(x[k]==v for k,v in expected.items()), 'FC receipt')
        require(x['pid'] > 0 and x['host'] > 0, 'worker PID')
        pids.update((x['pid'], x['host']))
        t = [x[k] for k in times]
        require(t==sorted(t) and cap['generation']<=t[0] and
                t[1]<=min(filled)<=max(filled)<=t[2] and t[-1]<=cap['go_ns'], 'barrier order')
        free = x['before_free']
        require(free == x['after_free'] and free>0, 'HBM changed during BUSY')
        if not simulated:
            visible = owner['total_bytes'] - owner['resident_pages']*owner['page_bytes'] - (256<<20)
            require(free == visible and 0 < x['resident_free'] < free and
                    (free-x['resident_free']) % owner['page_bytes'] == 0, 'physical page evidence')
        if pd:
            require(all(row[k]==rows[0][k] for k in times+['host']), 'same FC call')
    require(len(pids)==5, 'distinct owners and FC client')
    return rows


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: verify.py RUN_DIRECTORY')
    workspace = Path(sys.argv[1])
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tensor/card_reduce'))
    from verify import assess as capacity
    print(json.dumps(assess(workspace,capacity(0,workspace)),indent=2))
