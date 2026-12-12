"""Replay test-only setter refusal, including accepted operations, using the raw trace."""
import os
import csv
from replay import check_trace, require

VERSIONS={'k2rt-setter':'57d9095ec02285847e4e5796e873c2f50dbd9d898a73159dc40db663e91483e3',
    'libk2rt.so':'ddf0f788cd0380e6b90d7e1caa3f411c8325e3cdd724259b19feeb9615185a69',
    'libk2rt-kl1.so':'f9854a7da7069777e189e876326fb501311317f5c2a5aa1bea0de9315a74851e'}
SDK=(os.environ["K2RT_SDK_ROOT"] + '/xre/so/libxpurt.so.1')
EXPORTS='malloc free set_device memcpy stream_create stream_destroy wait create_cl_func launch_config launch_argument_set launch_async'.split()


def messages(route,phase):
    require(route in ('native','hal') and phase in ('first','second'),'probe selection')
    n=int(phase=='second')
    text=(f'PASS route={route} reject={phase} tasks={n} freed=7 replay=0 forwarded_setters={n*3} '
          f'busy={-3*n} drain={n-1} again=-1 calls_after_again=0 untouched=1')
    errors=[f'KL1 status=-6 sdk={79+n} operation=4 accepted={n} ambiguous=0 channel={2*n} close={-3*n} release=0']
    if route=='hal':
        errors.append(f'KL1_HAL allocations=5 releases=5 matched=2 dispatch_records=2 barriers=1 queues=1 launches={n} waits=0 sdk_error=-6')
    return text,errors


def replay_refusal(path,phase):
    require(phase in ('first','second'),'phase')
    n=int(phase=='second')
    ops=[]
    last=0
    with path.open(encoding='ascii',newline='') as f:
        for i,r in enumerate(csv.DictReader(f)):
            require(last<=int(r['start_ns'])<=int(r['end_ns']),'trace timestamps')
            last=int(r['end_ns'])
            require(int(r['rc'])==(79+n if i==20+5*n else 0),'sole denied call')
            ops.append((r['op'],*[int(r[k]) for k in 'abc']))
    require(len(ops)==29+6*n,'number of operations')
    setup,body,tail=ops[:19],ops[19:-8],ops[-8:]
    common=check_trace(setup+tail,0,False)
    stream=ops[1][1]
    require(stream>0 and tail[-1][:2]==('destroy',stream),'destroy after frees')
    addrs=[b+64 for op,a,b,c in setup if op=='alloc'][2:]
    first=ops[17][3]
    cfg=('config',4,16,stream)
    expected=[cfg]
    if n:
        expected.extend([('arg',8,8*j,addrs[j]) for j in range(3)])
        expected.extend([('launch',first,0,0),cfg])
    expected.append(('arg',8,0,addrs[2*n]))
    if n:
        expected.append(('wait',stream,0,0))
    require(body==expected,'bounded setters, dispatch, refusal, and wait before release')
    return dict(rejection=79+n,forwarded_setters=3*n,launches=n,stream_waits=n,matched_frees=common['matched_frees'],
                uploads=common['H2D_bytes'],readbacks=common['D2H_bytes'],again=-1,no_replay=True,
                cross_route_busy=-3 if n else None,drain=0 if n else None)


def verify_rejection(work,route,phase):
    out=(work/'stdout.log').read_text()
    err=(work/'stderr.log').read_text()
    text,errors=messages(route,phase)
    require(text in out.splitlines() and all(s in err for s in errors),'rejection status')
    require([s for s in err.splitlines() if s.startswith('next ')]==[f'next xpu_{k} {SDK}' for k in EXPORTS],'resolved SDK')
    return replay_refusal(work/'xre.csv',phase)
