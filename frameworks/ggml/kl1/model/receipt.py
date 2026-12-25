#!/usr/bin/env python3
"""Validate model ownership receipts independently of graph scratch receipts."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re

PREFIX = 'K2RT_MODEL56 '
FIELDS = {'weights','uploads','packed','written','detached','root_bytes','first_gen','last_gen','upload_ns','live','close'}
FIELD = re.compile(r'([a-z_]+)=([0-9]+)')


def check(lines, disabled=False):
    totals = {'roots':0,'owned_roots':0,'weights':0,'uploads':0,'packed':0,'written':0,'upload_ns':0,'physical_root_bytes':0}
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        if disabled or not line.startswith(PREFIX+'close '):
            raise ValueError('unexpected model receipt or ownership error')
        row = {}
        for token in line[len(PREFIX+'close '):].split():
            m = FIELD.fullmatch(token)
            if not m or m[1] in row:
                raise ValueError('invalid or duplicate receipt field')
            row[m[1]] = int(m[2])
        if row.keys() != FIELDS or row['weights'] != row['detached'] or row['live'] or row['close']:
            raise ValueError('incomplete model teardown')
        if row['packed'] > row['root_bytes'] or row['uploads'] < row['weights']:
            raise ValueError('inconsistent model root')
        if row['weights']:
            if not (0 < row['first_gen'] <= row['last_gen'] and row['last_gen']-row['first_gen']+1 >= row['uploads'] and
                    row['packed'] and row['written'] and row['upload_ns']):
                raise ValueError('invalid upload sequence')
            totals['owned_roots'] += 1
        elif any(row[k] for k in ('uploads','packed','written','first_gen','last_gen','upload_ns')):
            raise ValueError('unexpected owned data in an empty root')
        totals['roots'] += 1
        totals['physical_root_bytes'] += row['root_bytes']
        for k in ('weights','uploads','packed','written','upload_ns'):
            totals[k] += row[k]
    if not disabled and not totals['weights']:
        raise ValueError('no model weight was owned by K2RT')
    return totals


def self_test():
    line = PREFIX+'close weights=2 uploads=3 packed=1024 written=1176 detached=2 root_bytes=2048 first_gen=8 last_gen=11 upload_ns=123 live=0 close=0'
    assert check([line])['weights'] == 2 and check([],True)['weights'] == 0
    for old,new in [('detached=2','detached=1'),('last_gen=11','last_gen=9'),('live=0','live=1'),
                    ('packed=1024','packed=4096'),('uploads=3','uploads=1'),('close=0','close=1')]:
        try:
            check([line.replace(old,new)])
        except ValueError:
            continue
        raise ValueError('accepted mutation '+new)
    print('PASS model receipt and six negative cases')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('log',nargs='?',type=Path)
    p.add_argument('--disabled',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.log:
        print(json.dumps(check(args.log.read_text(encoding='utf-8',errors='replace').splitlines(),args.disabled),sort_keys=True))
    else:
        p.error('supply a log or --self-test')
