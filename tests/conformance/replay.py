"""Offline KL1 conformance checks. Only the Python 3.10+ standard library is needed."""
import csv
import hashlib
import json
from pathlib import Path
import re
import struct

INPUTS = ('x', 'w1', 'shifts', 'w2')
DATA_BYTES = [192, 4288, 192, 2176, 256]
IMAGES = {500:'d1c276182a73dab8836caf8e874a06bfaa8f2fa46e33c875591158e4f19d803a',
          340:'5e5c947e36ee181febecdc16031a83a9342e9910cd5d011d1aac1b5fecec129e'}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def oracle(x, w1, shifts, w2):
    require([len(x), len(w1), len(shifts), len(w2)] == [64,4096,64,2048], 'fixture shape')
    require(all(4 <= v <= 12 for v in shifts), 'unsupported shift')

    def dot(a, b):
        return sum(i*j for i,j in zip(a, b, strict=True))

    def requantize(v, bits):
        # Python divmod floors the signed quotient. Resolve negative ties down.
        quotient, remainder = divmod(v, 2**bits)
        half = 2**(bits-1)
        up = remainder > half or (v >= 0 and remainder == half)
        return max(-128, min(127, quotient + up))

    row = struct.unpack('64b', x)
    tmp = [requantize(dot(row, w),s) for w,s in zip(struct.iter_unpack('64b',w1), shifts, strict=True)]
    result = [dot(tmp, w) for w in struct.iter_unpack('64b', w2)]
    return struct.pack('64b',*tmp), struct.pack('<32i',*result)


def fixture(path):
    return oracle(*[(Path(path)/(k+'.bin')).read_bytes() for k in INPUTS])


def issued(raw, idle=True):
    summaries, counters = {}, {}
    for line in raw.splitlines():
        if not line.lstrip().startswith(b'tq'):
            continue
        match = re.fullmatch(rb'tq([0-7]): state=NORMAL #all=(\d+) #running=(\d+)', line)
        if match:
            require(match[1] not in summaries and (not idle or match[2]==match[3]==b'0'), 'invalid queue summary')
            summaries[match[1]] = True
            continue
        match = re.fullmatch(rb'tq([0-7]) : NORMAL / (\d+) / (\d+) / (\d+) / \d+ / \d+ / \d+', line)
        require(match and match[1] not in counters and (not idle or match[2]==match[3]==b'0'), 'invalid queue counter')
        counters[match[1]] = int(match[4])
    require(len(summaries)==len(counters)==8, 'incomplete queue set')
    return [counters[k] for k in sorted(counters)]


def check_delta(delta, expected):
    require(set(delta)=={'0','1'} and all(len(d)==8 for d in delta.values())
            and not any(delta['0']) and min(delta['1'])>=0 and sum(delta['1'])==expected, 'unexpected PD activity')


def chain(ops):
    require([op[0] for op in ops]==['config','arg','arg','arg','launch']*2+['wait'], 'unexpected graph operations')
    stream = ops[0][3]
    require(stream and ops[0]==ops[5]==('config',4,16,stream) and ops[10][1]==stream, 'configuration or wait stream')
    require(ops[4][1] and ops[9][1] and ops[4][1]!=ops[9][1], 'distinct functions')
    args = ops[1:4]+ops[6:9]
    require([a[1:3] for a in args]==[(8,0),(8,8),(8,16)]*2,'argument ABI')
    ptr = [a[3] for a in args]
    require(len(set(ptr))==5 and ptr[2]==ptr[3] and all(p>0 and not p%64 for p in ptr), 'intermediate or alias mismatch')
    return ptr[:3]+ptr[4:]


def check_state(s, route, n, audit=False):
    expected = dict(route=route, guards=bool(n), allocations=7, frees=7, launches=n*2, stream_waits=n,
                    upload_waits=1, h2d_bytes=8000, d2h_bytes=7104*bool(n)+128*n+896*audit, code_verified=audit,
                    primary=0, release_mask=0, consumed=1,
                    channel=0, queues=(n if route=='hal' else 0), views_released=(5 if route=='hal' else 0),
                    release_error=0, ambiguous=0, drain_error=0, status=0, close_status=0, pd=1,
                    failed=0, allocated_mask=0, uploaded_mask=0)
    for k, v in expected.items():
        require(s.get(k)==v, f'{route} state field {k} expected {v}, got {s.get(k)}')


def trace(path, n, audit=False):
    with path.open(encoding='ascii',newline='') as f:
        rows = list(csv.DictReader(f))
    ops = []
    end = 0
    for row in rows:
        start, finish = int(row['start_ns']), int(row['end_ns'])
        require(end<=start<=finish and row['rc']=='0', 'invalid XRE chronology or status')
        end = finish
        ops.append((row['op'],*(int(row[k]) for k in 'abc')))
    return check_trace(ops,n,audit)


def check_trace(ops,n,audit):
    names = [o[0] for o in ops]
    setup=['device','create']+['alloc','H2D']*2+['alloc']*5+['H2D']*5+['wait']+['D2H']*(2*audit)+['bind']*2
    start=len(setup)
    require(names[:start]==setup, 'unexpected setup calls')
    require(ops[0][0:2]==('device',1) and ops[16][:2]==('wait',0), 'PD or upload wait')
    stream = ops[names.index('create')][1]
    allocations, uploaded = {}, set()
    for op, a,b,c in ops[:start]:
        if op=='alloc':
            require(b and b not in allocations and c==0, 'unexpected allocation')
            allocations[b] = a
        if op=='H2D':
            require(allocations.get(b)==a and b not in uploaded, 'H2D bounds or duplicate')
            uploaded.add(b)
    require(list(allocations.values())==[512,384,*DATA_BYTES] and all(p%64==0 for p in allocations),'physical allocation sizes')
    code=list(allocations.items())[:2]
    require([o[1:3] for o in ops if o[0]=='bind']==code, 'code registration')
    handles=[o[3] for o in ops if o[0]=='bind']
    require(len(set(handles))==2 and min(handles)>0,'function handles')
    if audit:
        require([o[1:3] for o in ops[17:19]]==[(v,k) for k,v in code], 'physical code readbacks')
    ranges = sorted(allocations.items())
    require(all(p+s<=q for (p,s),(q,_) in zip(ranges,ranges[1:])), 'physical overlap')
    for i in range(n):
        segment = ops[start:start+12]
        ptr = chain(segment[:11])
        require([segment[4][1],segment[9][1]]==handles, 'launched unverified code')
        require(stream==segment[0][3] and segment[11][:3]==('D2H',128,ptr[-1]), 'result readback')
        require([allocations.get(p-64) for p in ptr]==DATA_BYTES, 'guarded argument mapping')
        if not i:
            first = segment
        require(first==segment, 'resident graph bindings changed')
        start+=12
    if n:
        require(sorted(o[:3] for o in ops[start:start+5])==sorted(('D2H',s,p-64) for s,p in zip(DATA_BYTES,ptr)), 'audit readbacks')
        start+=5
    tail = ops[start:]
    require(len(tail)==8 and [o[1] for o in tail if o[0]=='destroy']==[stream] and
            sorted(o[1] for o in tail if o[0]=='free')==sorted(allocations), 'release ownership')
    return dict(total_calls=len(ops), calls_to_launch=names.count('launch'), waits=names.count('wait'),
                H2D_bytes=sum(o[1] for o in ops if o[0]=='H2D'), D2H_bytes=sum(o[1] for o in ops if o[0]=='D2H'),
                HBM_requested_bytes=sum(allocations.values()), matched_frees=7,
                code_extent_bytes=[512,384], code_readback=audit,
                same_stream=True if n else None, same_intermediate=True if n else None, copies_between_launches=0, waits_between_launches=0)
