"""Independent scalar integer reference and exact placement/transfer checks."""
import hashlib
import json
from pathlib import Path
import struct
import sys

def require(ok, message):
    if not ok:
        raise ValueError(message)

def verify(folder, profile, stage):
    require(profile in ("auto","quota") and stage in ("single","audit"),"request")
    folder=Path(folder)
    r=json.loads((folder/"torch.json").read_text())
    require(r["closed"] is True and r["profile"]==profile and r["stage"]==stage and
            r["device"]=="kunlun:0" and r["torch"]=="2.11.0+cpu","framework")
    x=[[(i*t+10*i+5*t+15)%61-30 for t in range(128)] for i in range(32)]
    b=[[(t*j+7*j+9*t+63+j//13)%67-33 for j in range(256)] for t in range(128)]
    xy=bytes(v%256 for row in x+b for v in row)
    require(r["input_upload_bytes"]==len(xy) and
            r["inputs_sha256"]==hashlib.sha256(xy).hexdigest(),"inputs")
    tasks=[0,0]
    if stage=="audit":
        require(r["mixed_rejected"] is True and r["audit_download_bytes"]==69632 and
                "receipt" not in r and not (folder/"y.bin").exists(),"audit")
    else:
        require(r["output_device"]==r["device"] and r["dtype"]=="torch.int32" and
                r["shape"]==[32,256] and r["output_download_bytes"]==32768 and
                r["bdf"]=="0000:01:00.0" and 0<r["begin_ns"]<r["end_ns"],"output")
        cols=list(zip(*b))
        y=[sum(a*c for a,c in zip(row,col)) for row in x for col in cols]
        blob=(folder/"y.bin").read_bytes()
        require(blob==struct.pack("<8192i",*y),"integer reference")
        r.update(y_sha256=hashlib.sha256(blob).hexdigest(),checked=len(y))
        d=r["receipt"]
        quota=profile=="quota"
        owners=[0,1] if quota else [1]
        expected=dict(m=32,n=256,k=128,ordinal=0,budget=90000 if quota else 0,
                      axis=2 if quota else 1,count=len(owners),storage_pd=1,storage_d2h=36864,
                      storage_h2d=32768,transpose_bytes=32768,converted_elements=8192)
        require(expected.items()<=d.items(),"placement or storage transfer")
        width=256//len(owners)
        pids=set()
        for i,pd in enumerate(owners):
            s={k[2:]:v for k,v in d.items() if k.startswith(str(i)+".")}
            owner=dict(pd=pd,m0=0,n0=i*width,m=32,n=width,arena=4352+width*256,
                       status=0,sdk=0,launches=1,load_h2d=width*128+32,run_h2d=4112,run_d2h=width*128)
            require(owner.items()<=s.items() and s["pid"]>0 and s["pid"] not in pids and
                    r["begin_ns"]<=s["compute_begin"]<=s["compute_end"]<=r["end_ns"],"owner")
            pids.add(s["pid"])
            tasks[pd]+=1
    r.update(expected_tasks=tasks)
    return r

if __name__=="__main__":
    print(json.dumps(verify(*sys.argv[1:]),sort_keys=True))
