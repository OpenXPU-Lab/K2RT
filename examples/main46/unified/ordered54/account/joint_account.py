# SPDX-License-Identifier: Apache-2.0
import re

def account(log, delta, layers, *, legacy=False):
    def check(ok, msg):
        if not ok:
            raise ValueError(msg)
    def parse(prefix, rest):
        entries = re.findall(re.escape(prefix) + rest, log)
        check(len(entries) == log.count(prefix), prefix)
        return [tuple(map(int, row)) for row in entries]

    check('K43 resident_wsd=1 other_hbm=0' in log and log.count('K41 pool=') == 27, 'plan')
    scalar = parse('K41 layer=', r'(\d+) pd=([01]) status=0 launches=36 waits=4 ns=(\d+) copy_ns=\d+ validation_ns=\d+ stages=[0-9,]+ h2d=(\d+) d2h=60736')
    hits = parse('K42 wsd layer=', r'(\d+) pd=([01]) hits=8')
    check([x[:2] for x in scalar] == hits, 'resident WSD')
    if legacy:
        check('K54 bind' not in log and ' g32=' not in log, 'legacy logs only')
        log = re.sub(r'(^K46 (?:batch|routes) layer=[^\n]*? g16=\d+)(?= |\r?\n|\Z)',
                     r'\1 g32=0', log, flags=re.M)
    binds = [tuple(map(int, m.groups())) for m in re.finditer(
        r'^K54 bind pd=([01]) images=3 bytes=18240 ns=(\d+)\r?$', log, re.M)]
    check(len(binds) == log.count('K54 bind '), 'K54 bind ')
    bind_positions = [m.start() for m in re.finditer(re.escape('K54 bind '), log)]
    batch_positions = [m.start() for m in re.finditer(re.escape('K46 batch layer='), log)]
    first_wide = {}
    tiles = parse('K46 batch layer=', r'(\d+) pd=([01]) rows=(\d+) groups=(\d+) launches=(\d+) waits=4 status=0 first=(\d+) g4=(\d+) g8=(\d+) g16=(\d+) g32=(\d+) ns=(\d+) h2d=(\d+) d2h=(\d+) h_repair_h2d=(\d+) x_zero_words=\d+ h_zero_words=\d+ dispatch=0 invalid_h_rows=0 retire=0 ')
    callbacks = parse('K2RT41 event=top8 ', r'seq=(\d+) layer=(\d+) status=0 valid=1 abi_us=\d+ rows=(\d+)')
    routes = parse('K46 routes layer=', r'(\d+) rows=(\d+) groups=(\d+) g4=(\d+) g8=(\d+) g16=(\d+) g32=(\d+)(?= |\r?\n|\Z)')
    check([(l, int(l >= 22)) for _, l, r in callbacks if r == 1] == hits, 'single callbacks')
    check(all(1 <= r <= 4096 for _, _, r in callbacks), 'row limit')
    check([(l, r) for _, l, r in callbacks if r > 1] == [(l, r) for l, r, *_ in routes if r > 1], 'graph')
    check(set(l for _, l, _ in callbacks) == set(layers), 'coverage')
    rows, launches = [0, 0], [0, 0]
    h2d = 0
    grouped = {}
    for l, pd, elapsed, tx in scalar:
        check(tx in (8256, 24640), 'single transfer')
        rows[pd] += 1
        launches[pd] += 36
        h2d += tx
    idx = 0
    for l, r, g, c4, c8, c16, c32 in routes:
        check(c4+c8+c16+c32 == g, 'graph widths')
        left = g
        if r == 1:
            check(not g, 'single group')
            continue
        offset = 0
        while offset < r:
            check(idx < len(tiles), "missing batch")
            layer, pd, n, groups, issued, first, g4, g8, g16, g32, ns, tx, rx, extra = tiles[idx]
            check((l, int(l >= 22), (32 if g32 and r-offset >= 32 else min(16, r-offset)), offset) == (layer, pd, n, first), 'tile')
            check(groups == g4+g8+g16+g32 and 4*g4+8*g8+16*g16+32*g32 <= 8*n, 'slots')
            check(g4 <= 8*(n//4) and g8 <= 8*(n//8) and g16 <= 8*(n//16) and g32 <= 8*(n//32), 'width')
            check(issued == 36*n-8*g4-20*g8-44*g16-92*g32, 'dispatch')
            c4, c8, c16 = c4-g4, c8-g8, c16-g16
            c32 -= g32
            if g32:
                first_wide.setdefault(pd, batch_positions[idx])
            offset += n
            check(tx == 8256*n+extra and extra % 16384 == 0 and extra <= 16384*n and rx == 60736*n, 'transfer')
            rows[pd] += n
            launches[pd] += issued
            h2d += tx
            left -= groups
            idx += 1
            item = grouped.setdefault(l, dict(rows=0, groups=0, ns=0))
            item['rows'] += n
            item['groups'] += groups
            item['ns'] += ns
        check(left == c4 == c8 == c16 == c32 == 0 and offset == r, 'dynamic group count')
    check(idx == len(tiles), 'tile count')
    check(len(set(pd for pd, _ in binds)) == len(binds), 'duplicate bind')
    check(set(pd for pd, _ in binds) == first_wide.keys(), 'bind domains')
    check(all(pos < first_wide[pd] for (pd, _), pos in zip(binds, bind_positions)), 'late bind')
    check(len(binds) == log.count('K54 bind'), 'malformed bind')
    binding_bytes = 18240 * len(binds)
    heads = log.count('K44 head ns=')
    check(heads > 0 and heads == log.count('K2RT44 event=head status=0 ') == log.count('K2RT44 event=head status='), 'head')
    launches = [v+2*heads for v in launches]
    waits = 4*(idx+len(scalar))+2*heads
    schedule = {0: (9, 4096), 1: (12, 4608), 2: (9, 4096), 4: (12, 4608), 5: (10, 4096), 6: (9, 4096), 8: (12, 5120), 9: (11, 4608), 10: (11, 4096), 12: (10, 4096), 13: (11, 4096), 14: (11, 4096), 16: (11, 4096), 17: (11, 4096), 18: (11, 4096), 20: (11, 4096), 21: (11, 4096), 22: (11, 4096), 24: (10, 4096), 25: (10, 4096), 26: (10, 4096), 28: (12, 5120), 29: (12, 4608), 30: (13, 5632), 32: (13, 5632), 33: (12, 4608), 34: (11, 4608), 36: (11, 4608), 37: (12, 4608), 38: (9, 4096)}
    core = parse('K46GDN layer=', r'(\d+) pd=([01]) rows=(\d+) launches=(\d+) waits=(\d+) h2d=(\d+) d2h=(\d+) wall_ns=(\d+)')
    graph = parse('K46 gdn_graph layer=', r'(\d+) rows=(\d+) status=0 abi_us=(\d+)')
    check([(l,r) for l,p,r,*_ in core] == [(l,r) for l,r,_ in graph], 'GDN graph coverage')
    check(core and not len(core)%30, 'missing GDN')
    check([l for l,*_ in core]==list(schedule)*(len(core)//30), 'GDN order')
    check(not log.count('K46 gdn_cpu '), 'GDN unexpected CPU')
    states = parse('K46GDN state layer=',r'(\d+) pd=([01]) rows=(\d+) hit=(\d+) saved_h2d=(\d+)')
    check(len(core)==len(states),'state counter')
    c0=c1=tx=rx=elapsed=saved=0
    for i,(l,p,r,n,w,u,v,t) in enumerate(core):
        count,status=schedule[l]
        check(p==int(l>=22) and 1<=r<=4096 and core[i-i%30][2]==r,'GDN dispatch shape')
        sl,sp,sr,hit,amount=states[i]
        check((sl,sp,sr)==(l,p,r) and hit in (0,1) and (not hit or r==1 and i>=30) and amount==hit*2195456,'state reuse')
        saved+=amount
        check(u+amount==v==2195456+r*(8192+status) and n==r*count and w==r, 'GDN transfers')
        launches[p]+=n
        waits+=w
        tx+=u
        rx+=v
        elapsed+=t
        c0+=n
        c1+=w
    h2d+=tx
    check(parse('K41 closed=', r'1 rc=0 pd0=(\d+) pd1=(\d+) launches=(\d+) waits=(\d+)') == [(*rows,sum(launches),waits)], 'totals')
    check(len(delta) == 2 and all(len(d) == 8 and min(d) >= 0 and sum(d) == v for d,v in zip(delta,launches)), 'queues')
    h2d += 16384*heads
    d2h = rx+60736*sum(rows)+993280*heads
    (a,b,c), = parse('K41 ready ', r'allocations=\d+ bindings=\d+ h2d_pd0=(\d+) h2d_pd1=(\d+) d2h=(\d+)')
    check(parse('K41 before_close ', r'report_rc=0 attempts=(\d+) h2d=(\d+) d2h=(\d+) pending=0 ambiguous=0') ==
          [(sum(launches),a+b+h2d,c+d2h)], 'traffic')
    return dict(gdn=dict(saved=saved,rows=c1//30, calls=len(core), launches=c0,waits=c1,tx=tx,rx=rx,wall_ns=elapsed),rows=rows, top8_rows=sum(rows), grouped=grouped, m4=sum(t[6] for t in tiles),
                m8=sum(t[7] for t in tiles), m16=sum(t[8] for t in tiles), m32=sum(t[9] for t in tiles),
                lazy_bind=dict(domains=[pd for pd, _ in binds], ns_by_pd=dict(binds),
                               code_h2d_bytes=binding_bytes, code_d2h_bytes=binding_bytes),
                batches=idx, single=len(scalar), heads=heads, queues=delta, submissions=sum(launches),
                waits=waits, hot_h2d=h2d, hot_d2h=d2h)
