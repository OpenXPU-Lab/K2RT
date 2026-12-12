"""Offline review of fixed artifacts and one supplied receipt. Does not prove its provenance."""
import argparse
import json
from pathlib import Path
from fixture import EVIDENCE, SRC, sha, check, BASES
from review import DATA, PINS, STACK, inspect, run, review
from verify_iq import verify

RELEASE={"iq2.bin":PINS["bin"],"request.bin":DATA[0],"arena.bin":DATA[1],"result.bin":DATA[2],
         "k2rt-iq2":"88f88a6034b86462597e7f5e4bd2eaf2159775c97a867ec7bfe4f6fd34e73cbc",
         "libk2rt.so":"20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b"}

def verify_local(host,kernel):
    check({p.name:sha(p.read_bytes()) for p in (host/"private").iterdir()}==RELEASE,"private release")
    for line in (host/"hashes.txt").read_text().splitlines():
        digest,name=line.split("  ")
        path=(host/"private"/Path(name).name) if name.startswith("/out/private/") else SRC/name
        check(sha(path.read_bytes())==digest,name)
    prog,record=inspect(kernel)
    check(record["padded_sha256"]=="3bd92b33f37d854a6b3aa02e425ffc155069b822ca2505ec80d41be37535c946",
          "transfer tail")
    raw=(host/"private/request.bin").read_bytes()
    rejected=0
    for offset,value in [(0,0),(0,65),(4,8),(4,raw[8]),(32,raw[4])]:
        req=raw[:offset]+bytes([value])+raw[offset+1:]
        for cluster in range(4):
            for core in range(16):
                logs,steps,_=run(prog,STACK,cluster,core,(req,b"",bytearray()),BASES)
                check([item[:3] for item in logs]==([[0,0,64]] if core<4 else []),"unexpected DMA")
                rejected+=1
    return rejected

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("mode",choices=("audit","run"))
    cli.add_argument("label")
    cli.add_argument("--host",default="h1")
    cli.add_argument("--kernel",default="k5")
    args=cli.parse_args()
    check(all(i.isalnum() for i in (args.label,args.host,args.kernel)),"label")
    h,k,out=(EVIDENCE/i for i in (args.host,args.kernel,args.label))
    rejected=verify_local(h,k)
    report=verify(args.directory,args.mode,"iq2")
    bases=report["receipt"]["payloads"][1:]
    review(k,h/"private",bases,out)
    report.update(negative_workers=rejected,source=str(args.directory),
                  provenance_verified=False,launch_approved=False,release=RELEASE)
    (out/"checked.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
