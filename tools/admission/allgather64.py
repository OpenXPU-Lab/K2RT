"""Two independent KL1 owners. AllGather in PD order through a blocking host barrier."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

REPORT=re.compile(r'K2RT_RANK pd=([01]) pid=(\d+) generation=1 input=(0x[0-9a-f]+) output=(0x[0-9a-f]+) alloc=2 free=2 H2D=192 D2H=192 upload_waits=2 consumed=1 release=0')


def require(ok,why):
    if not ok:raise ValueError(why)


def check_rank(folder,rank,pid,*,mapped=False):
    lines=(folder/'stderr.log').read_text().splitlines()
    found=[REPORT.fullmatch(row) for row in lines if row.startswith('K2RT_RANK')]
    require(len(found)==1 and found[0] and (int(found[0][1]),int(found[0][2]))==(rank,pid),'rank owner')
    a,b=[int(found[0][i],16) for i in (3,4)]
    require(a>0 and b>0 and a%64==b%64==0 and (a+64<=b or b+128<=a),'rank buffers')
    with (folder/'xre.csv').open(encoding='ascii',newline='') as f:
        reader=csv.DictReader(f)
        if mapped:
            require(reader.fieldnames==['op','rc','a','b','c'],'trace header')
        events=[(r['op'],*[int(r[k]) for k in ('rc','a','b','c')]) for r in reader]
    if mapped:
        from runpy import run_path
        require(events,'rank mapping trace missing')
        prefix=run_path(str(Path(__file__).resolve().parents[2]/'runtime/transport/transfer.py'))['verify_mapping'](events,rank,True)
    else:
        prefix=[('device',0,rank,0,0)]
    n=len(prefix)
    require(len(events)==n+12 and events[n][2]>0,'stream and event count')
    stream=events[n][2]
    expect=prefix+[('create',0,stream,0,0),('alloc',0,64,a,0),('alloc',0,128,b,0)]
    for size,ptr in [(64,a),(128,b)]:
        expect.extend([('H2D',0,size,ptr,0),('wait',0,0,0,0),('D2H',0,size,ptr,0)])
    expect.extend([('free',0,b,0,0),('free',0,a,0,0),('destroy',0,stream,0,0)])
    require(events==expect,'rank SDK trace')
    report=dict(pd=rank,pid=pid,input=hex(a),output=hex(b),freed=2,H2D=192,D2H=192,upload_waits=2,launches=0)
    if mapped:
        report['sdk_slot']=prefix[-5][2]
    return report


def allgather64(blocks,executable,workdir,*,mapped=False):
    """Accept exactly two immutable blocks. No device pointers leave the endpoint process."""
    require(type(blocks) in (tuple,list) and len(blocks)==2 and
            all(type(x) is bytes and len(x)==64 for x in blocks),'two immutable 64-byte inputs')
    require(not os.environ.get('LD_PRELOAD'),'preload forbidden')
    path=Path(executable).resolve(strict=True)
    root=Path(workdir).resolve(strict=True)
    folders=[root/'rank0',root/'rank1']
    for folder in folders:folder.mkdir(mode=0o700)
    procs=[]
    try:
        for rank,folder in enumerate(folders):
            with (folder/'stderr.log').open('xb') as err:
                procs.append(subprocess.Popen([str(path),str(rank)],cwd=folder,stdin=subprocess.PIPE,
                                              stdout=subprocess.PIPE,stderr=err))
        require(procs[0].pid!=procs[1].pid,'owner isolation')
        for p,data in zip(procs,blocks,strict=True):
            p.stdin.write(data)
            p.stdin.flush()
        # Every rank has a live owning worker until both first-stage completions.
        gathered=[p.stdout.read(64) for p in procs]
        require(gathered==list(blocks) and all(p.poll() is None for p in procs),'source readback or barrier')
        frame=b''.join(gathered)
        for p in procs:
            p.stdin.write(frame)
            p.stdin.close()
        results=[p.stdout.read() for p in procs]
        require(all(p.wait()==0 for p in procs) and results==[frame,frame],'rank release or gathered output')
        receipts=[check_rank(f,i,procs[i].pid,mapped=mapped) for i,f in enumerate(folders)]
        report=dict(kind='host-staged-allgather',payload_bytes_per_rank=64,output_bytes_per_rank=128,
                    barrier='both source D2H complete before either output H2D',ranks=receipts,
                    sha256=hashlib.sha256(frame).hexdigest())
        return tuple(results),report
    finally:
        # EOF, never a forced kill: leave each worker to drain and close its own rank.
        for p in procs:
            if p.stdin and not p.stdin.closed:
                try:p.stdin.close()
                except BrokenPipeError:pass
        for p in procs:
            if p.stdout and not p.stdout.closed:
                p.stdout.read()
                p.stdout.close()
            p.wait()


def samples():
    return tuple(bytes((rank*137+17*i+11)%256 for i in range(64)) for rank in range(2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('worker',type=Path)
    ap.add_argument('--mapped',action='store_true',help='require the complete SDK device mapping trace')
    args=ap.parse_args()
    results,report=allgather64(samples(),args.worker,Path.cwd(),mapped=args.mapped)
    for rank,block in enumerate(results):
        with open(f'rank{rank}.bin','xb') as f:f.write(block)
    with open('allgather.json','x') as f:json.dump(report,f,indent=2)
    print('host-staged allgather ranks=2 input=64 output=128 tasks=0 alloc=4 free=4 verified=1')
