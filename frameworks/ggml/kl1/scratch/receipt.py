#!/usr/bin/env python3
"""Validate the allocation and retirement ledger of one frontend scratch arm."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re

PREFIX = 'K2RT_SCRATCH56 '
KEY = re.compile(r'([a-z_]+)=(0x[0-9a-f]+|[0-9]+)')
FIELDS = {
    'acquire': {'owner','id','logical','reserved','va','align'},
    'retire': {'id','cleared','status'},
    'close': {'capacity','backings','arena_peak','acquired','retired','live','peak_roots','logical_peak','pending',
              'unpublished','guards','guard_failures','pressure_fences','close','retained','first'},
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def audit(lines, disabled=False):
    active, used = {}, set()
    owner, peak, logical_peak, peak_roots, close = None, 0, 0, 0, None
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        require(not disabled and close is None,'unexpected scratch event')
        op, *fields = line[len(PREFIX):].strip().split()
        require(op in FIELDS,'scratch error or unknown operation')
        kv = {}
        for field in fields:
            match = KEY.fullmatch(field)
            require(match and match[1] not in kv,'invalid or duplicate field')
            kv[match[1]] = int(match[2],16 if match[2].startswith('0x') else 10)
        require(kv.keys() == FIELDS[op],'missing or unexpected fields')
        if op == 'acquire':
            owner = kv['owner'] if owner is None else owner
            require(owner and kv['owner'] == owner and kv['id'] and kv['id'] not in used,'owner or token reuse')
            size, address = kv['logical'], kv['va']
            require(0 < size <= 1 << 30 and address >= 256 and address % 256 == 0 and kv['align'] == 256,
                    'logical size or payload alignment')
            require(kv['reserved'] == (size + 255) // 256 * 256 + 512,'lease extent')
            low, high = address - 256, address - 256 + kv['reserved']
            require(high < 1 << 64 and all(high <= a or b <= low for a,b,_ in active.values()),'live root overlap')
            active[kv['id']] = (low,high,size)
            used.add(kv['id'])
            peak = max(peak,sum(b-a for a,b,_ in active.values()))
            logical_peak = max(logical_peak,sum(n for _,_,n in active.values()))
            peak_roots = max(peak_roots,len(active))
        elif op == 'retire':
            require(kv['id'] in active and kv['cleared'] == 1 and kv['status'] == 0,'invalid retirement')
            del active[kv['id']]
        else:
            close = kv
    if disabled:
        return {'scratch': False}
    require(bool(used) and close is not None and not active,'missing close or live roots')
    require(close['backings'] == 1 and close['acquired'] == close['retired'] == len(used),'arena ledger')
    require(close['peak_roots'] == peak_roots and close['logical_peak'] == logical_peak and
            close['arena_peak'] == peak and close['capacity'] >= peak,'peak extent')
    require(close['guards'] == len(used) and not any(close[k] for k in
            ('live','pending','unpublished','guard_failures','close','retained','first')),'final guards or drain')
    return {'scratch': True, **close}


def self_test():
    good = (PREFIX+'acquire owner=7 id=1 logical=257 reserved=1024 va=0x2000 align=256\n'+
            PREFIX+'retire id=1 cleared=1 status=0\n'+
            PREFIX+'close capacity=1048576 backings=1 arena_peak=1024 acquired=1 retired=1 live=0 peak_roots=1 '+
                   'logical_peak=257 pending=0 unpublished=0 guards=1 guard_failures=0 pressure_fences=0 close=0 retained=0 first=0\n')
    require(audit(good.splitlines())['logical_peak'] == 257,'valid receipt')
    require(audit([],True) == {'scratch':False},'disabled receipt')
    for old,new in [('cleared=1','cleared=0'),('va=0x2000','va=0x2001'),('pending=0','pending=1'),
                    ('guards=1','guards=0'),('peak_roots=1','peak_roots=2'),('owner=7','owner=0')]:
        try:
            audit(good.replace(old,new).splitlines())
        except ValueError:
            continue
        raise ValueError('accepted mutation: '+new)
    print('PASS scratch receipt and six negative cases')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('log',nargs='?',type=Path)
    parser.add_argument('--disabled',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.log:
        print(json.dumps(audit(args.log.read_text(encoding='utf-8',errors='replace').splitlines(),args.disabled),sort_keys=True))
    else:
        parser.error('supply a log or --self-test')
