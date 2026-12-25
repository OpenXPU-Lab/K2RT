# SPDX-License-Identifier: Apache-2.0
"""Independent address and schedule replay for simple V7 GEMV on K2048.
No model, driver, SDK or subprocess. Checks source and optionally deployed assets.
"""
from pathlib import Path
from hashlib import sha256
import sys, json

def need(ok, reason):
    if not ok: raise ValueError(reason)

def verify(root,name,digest,source=False):
    if root.is_file():
        import tarfile
        with tarfile.open(root) as tf:
            entries=[m for m in tf if m.name=="fixed/"+name]
            need(len(entries)==1 and entries[0].isfile(),"single image")
            b=tf.extractfile(entries[0]).read()
    else:
        b=(root/name).read_bytes()
    if source:b=b.replace(b'\r\n',b'\n')
    need(sha256(b).hexdigest()==digest,name)

def layout(n,wrong=""):
    need(n in (256,5632,6144),"width")
    t=n//64
    h=t*64*512
    s=t*64*64
    length=n*18*64
    need(h*2+2*s==length,"packed")
    # Width only changes the number of whole tiles. K=2048 is a single
    # EW reduction of 64 K32 partials, not multiple accumulator updates.
    live=[(i,) for i in range(64)]
    while len(live)>1:
        half=len(live)//2
        live=[a+b for a,b in zip(live[:half],live[half:])]
    need(sorted(live[0])==list(range(64)),"tree")
    expected={(i,j) for i in range(2) for j in range(t)}
    ports,external={},{}
    for cl in range(4):
        roles=[[] for _ in range(8)]
        pipes={}
        for cid,delay in enumerate([0,0,2,1,1,3,4,5]):
            for step in range(t*2//4+5):
                index=step-delay
                if index<0 or index>=t*2//4:continue
                mat,tile=divmod(cl+4*index,t)
                need(mat in (0,1),"mat")
                roles[cid].append((mat,tile))
                # Operand offsets measured in bytes within their actual
                # independent MatDesc. Compare against row/port packing.
                if cid in (0,1):
                    port=cid
                    src=0 if wrong=="W" else mat
                    base=(h+s)*port
                    scales=base+h+(64 if wrong=="S" else 0)
                    block=tile*64
                    for idx in range(64):
                        off=base+tile*32768+idx*512
                        ds=scales+tile*4096+idx*64
                        need((src,off,ds)==(mat,port*(h+s)+(block+idx)*512,
                             port*(h+s)+h+(block+idx)*64),"wrong weight/scale")
                    for field,b,e in (("w",base+tile*32768,base+(tile+1)*32768),
                                      ("s",scales+tile*4096,scales+(tile+1)*4096)):
                        need(0<=b<e<=length,"out of span")
                        ports.setdefault(mat,[]).append((b,e))
                    if port==0:
                        for field in ("ws","y"):
                            slot=0 if wrong==field else mat
                            need(slot==mat,"descriptor")
                            external.setdefault((field,slot),[]).append((tile*256,(tile+1)*256))
                # Reuse events from run_generic in bytes or vector slots.
                if cid==0:
                    for space,slots,start,finish in (
                        ("L2 input",2,0,1),("L1W",2,1,2),("L1E P",2,2,3),
                        ("L1E scale",3 if wrong!="slot" else 1,1,3),
                        ("L2E",4,3,4),("L2R",4,4,5)):
                        key=(space,index%slots)
                        need(pipes.get(key,-1)<index+start,"premature overwrite")
                        pipes[key]=index+finish
                    buf,sslot=index%2,index%3
                    need(buf*49152+32768<=98304 and 98304+buf*12288+8192<=122880 and
                         122880+buf*256+256<=131072,"L2 input byte aperture")
                    need(buf*3072+1536+1024<=6144,"L1W")
                    need(buf*384+256<=768 and 768+sslot*384+256<=1920 and
                         1920+256<=2304 and 4056+4<=4064 and 4064+sslot*4+4<=4096,"L1E")
        need(all(v==roles[0] for v in roles),"role stream")
        for pair in roles[0]:expected.remove(pair)
    need(not expected,"tile coverage")
    def full(regions,nbytes):
        at=0
        for b,e in sorted(regions):
            need(at==b and b<e,"gap/alias")
            at=e
        need(at==nbytes,"tail")
    for i in range(2):
        full(ports[i],length)
        for f in ("y","ws"):full(external[f,i],n*4)
    return dict(k=2048,n=n,blocks=64,tiles_per_matrix=t,tiles_per_cluster=t//2,
                W_bytes_each=length,ws_bytes_each=n*4,y_bytes_each=n*4,
                aq_read=2048,as_read=256,abi_bytes=11*8+3*4)

if __name__=="__main__":
    need(len(sys.argv) in (2,3),"audit.py LIB_SRC [FIXED_KERNEL_DIR]")
    root=Path(sys.argv[1])
    verify(root,"kernels/kunlun-q4-q8-gemv-gen.xpu","a9d0a3f92886d63c11bdbff10684e7aa3f2618ea3fe25f11e233bcd82f2826f4",True)
    verify(root,"kernels/q4-q8-common.h","58706f382c82f84f41b1556aef0732936e8d5633e2174a1bdc06128ccc28a10b",True)
    verify(root,"src/q4-common.inc","61ed2ce4e7ce8b9e4f692dbf040f2fc9c1c8358d78362e9dd9efced8a1eb89b4",True)
    if len(sys.argv)==3:
        verify(Path(sys.argv[2]),"kunlun-q4-q8-gemv-gen.bin","2c17c9059ba4ee4972411bdda6f193f302663066d6e8574ca212d49f7918163c")
        verify(Path(sys.argv[2]),"kunlun-q4-q8-gemv-gen.entry","928a331a121a1980b14da1ca30ded36cf4ea72b9060d343d22ffb2baf55d5ee7")
    results=[]
    count=0
    for n in (256,5632,6144):
        results.append(layout(n))
        for mutation in ("W","S","ws","y","slot"):
            try: layout(n,mutation)
            except ValueError:count+=1
            else:raise RuntimeError((n,mutation))
    print(json.dumps(dict(shapes=results,negative=count,source=True,images=len(sys.argv)==3),sort_keys=True))
