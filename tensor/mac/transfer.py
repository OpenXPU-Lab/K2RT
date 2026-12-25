"""Independent SDNN image and guarded buffer oracle. No SDK calls."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import struct
import csv

def ensure(ok,msg):
    if not ok:raise ValueError(msg)
def digest(data):
    return sha256(data).hexdigest()
def blocks(images):
    code=(images/"cdnn_mac_int16_pipe2.bin").read_bytes()
    ensure(len(code)==4056 and digest(code)=="39bbdbf87e48e8bda1f5713de1795d7078763209a1f1712759b85392f87eb63d","logical image")
    ensure((images/"cdnn_mac_int16_pipe2.entry").read_bytes()==b"_Z20cdnn_mac_int16_pipe2PfPKsS1_iiiiiii\n","entry")
    code=code+bytes(40)
    ensure(digest(code)=="3b640ab0b5b7da52605881dfe2185a0c1c781cef09693fd0342e09de93930d9c","zero tail")
    a=struct.pack("<8192h",*(i%255-127 for i in range(8192)))
    b=struct.pack("<4096h",*((i*13+7)%255-127 for i in range(4096)))
    c=bytes([0xcc])*32768
    return [bytes([0xa0+i])*64+p+bytes([0x50+i])*64 for i,p in enumerate([code,a,b,c])]

def check(folder,expected):
    with (folder/"xre.csv").open() as f:r=list(csv.DictReader(f))
    ops=[x["op"] for x in r]
    ensure(ops==["device","create"]+["alloc","H2D","wait","D2H"]*4+["free"]*4+["destroy"],"SDK operation order")
    ensure(all(int(x["rc"])==0 for x in r) and int(r[0]["a"])==1,"SDK status/PD")
    addresses=[]
    for i,b in enumerate(expected):
        alloc,up,wait,down=r[2+4*i:6+4*i]
        base=int(alloc["b"])
        ensure(0<base<=2**64-len(b) and base%64==0 and base%2**32+len(b)<=2**32,"address range")
        ensure(all(end<=base or base+len(b)<=start for start,end in addresses),"overlap")
        addresses.append((base,base+len(b)))
        ensure(all(int(x["b"])==base and int(x["a"])==len(b) for x in (alloc,up,down)) and int(wait["a"])==0,"transfer range")
    ensure(sorted(int(x["a"]) for x in r if x["op"]=="free")==sorted(a for a,_ in addresses),"release identity")
    ensure(r[1]["a"]==r[-1]["a"] and int(r[1]["a"])!=0,"stream")
    ensure((folder/"roundtrip.bin").read_bytes()==b"".join(expected),"guard, padding or payload mismatch")
    return addresses
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",type=Path);p.add_argument("--check",type=Path);p.add_argument("--write",type=Path)
    a=p.parse_args()
    data=blocks(a.images)
    result={"kind":"host-staged SDNN buffers only","bind":False,"launch":False,
            "sizes":list(map(len,data)),"hashes":list(map(digest,data)),"roundtrip":digest(b"".join(data))}
    if a.write:
        a.write.mkdir(parents=True,exist_ok=True)
        for name,b in zip(("code","A","B","C"),data):(a.write/(name+".guarded")).write_bytes(b)
    if a.check:result["ranges"]=check(a.check,data)
    print(json.dumps(result,indent=2))
