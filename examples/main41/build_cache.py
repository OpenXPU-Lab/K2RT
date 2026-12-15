"""Read-only overlay for the hot CPU tensors. Never cache PLE, embeddings, MTP or offloaded tensors."""
from pathlib import Path
import os,hashlib,shutil,json,sys
def check(v,what):
    if not v:raise ValueError(what)
def run():
    if len(sys.argv)!=2:
        raise SystemExit('Run in an empty local directory: python3 build_cache.py /path/model.gguf')
    layout=Path(__file__).resolve().parent/'native/deployment/iq3s-layout.json'
    spec=json.loads(layout.read_bytes())
    check(spec['schema']=='k2rt.main41.plan.v1' and len(spec['other'])==829,'layout')
    plan={'hot':[dict(offset=w['at'],size=w['bytes'],name=str(w['at']),sha256=w['sha256'])
                 for w in spec['other']]}
    src=Path(sys.argv[1]).resolve(strict=True)
    check(not any(c.isspace() for c in str(Path.cwd())),'local cache path contains whitespace')
    check(not any(Path.cwd().iterdir()),'use a fresh private cache directory')
    os.umask(0o077)
    st=src.stat()
    check(st.st_size==15537914144,'GGUF')
    out=Path.cwd()/'hot.pages'
    # Whole pages for shared boundary bytes, coalesced before remapping.
    spans=[]
    for t in sorted(plan['hot'],key=lambda t:t['offset']):
        a=t['offset']//4096*4096
        b=(t['offset']+t['size']+4095)//4096*4096
        if spans and a<=spans[-1][1]:
            spans[-1][1]=max(b,spans[-1][1])
            spans[-1][2].append(t)
        else:spans.append([a,b,[t]])
    size=sum(b-a for a,b,_ in spans)
    check(size==8140701696,'cache capacity')
    check(shutil.disk_usage(out.parent).free-size>2250<<20,'disk')
    records=[]
    with open(src,'rb') as f,open(out,'x+b') as dst:
        for i,(a,b,items) in enumerate(spans):
            off=dst.tell()
            digest=hashlib.sha256()
            hashes=[hashlib.sha256() for _ in items]
            f.seek(a)
            for pos in range(a,b,8<<20):
                n=min(b-pos,8<<20)
                block=f.read(n)
                check(len(block)==n,'read')
                digest.update(block)
                for t,ctx in zip(items,hashes):
                    j=t['offset']-pos
                    if j<n and j+t['size']>0:ctx.update(memoryview(block)[max(0,j):min(n,j+t['size'])])
                check(dst.write(block)==n,'cache')
            for t,ctx in zip(items,hashes):check(ctx.hexdigest()==t['sha256'],t['name'])
            dst.flush()
            os.fsync(dst.fileno())
            os.posix_fadvise(dst.fileno(),off,b-a,os.POSIX_FADV_DONTNEED)
            os.posix_fadvise(f.fileno(),a,b-a,os.POSIX_FADV_DONTNEED)
            records.append((f'{out} {off} {a} {b-a}',digest.hexdigest()))
            if i%10==0:print(i,off,flush=True)
        check(dst.tell()==size and st.st_mtime_ns==src.stat().st_mtime_ns,'source drift')
    out.chmod(0o400)
    with open('hashes.json','x') as f:json.dump(records,f)
    with open('map.txt','x') as f:
        print(src,file=f)
        print(st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino,file=f)
        for row,h in records:print(row,file=f)
    print('sealed',len(records),size,shutil.disk_usage(out.parent).free)
if __name__=='__main__':run()
