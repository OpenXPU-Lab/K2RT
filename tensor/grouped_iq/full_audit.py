"""Verify a T=64 receipt and reduce its actual returned words in frozen slot order."""
from pathlib import Path
import argparse,json
from fixture import SRC,EVIDENCE,check,sha
from review import PINS,inspect
from full_review import PINS_FULL,reduce_route,execute
from verify_full import verify

RELEASE={"iq2.bin":PINS["bin"],"request.bin":PINS_FULL[0],"arena.bin":PINS_FULL[1],"result.bin":PINS_FULL[2],
         "k2rt-iq2-full":"9028eee33788e04051553617963cbd90831291c281ccdecb5b8a863a97da87e1",
         "libk2rt.so":"20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b"}

def audit(root,mode,label,*,replay=True):
    h,k,a=map(lambda x:EVIDENCE/x,["fh1","k5","a1"])
    check({p.name:sha(p.read_bytes()) for p in (h/"private").iterdir()}==RELEASE,"private release")
    for line in (h/"hashes.txt").read_text().splitlines():
        digest,name=line.split("  ")
        path=(h/name[5:]) if name.startswith("/out/") else SRC/name
        check(sha(path.read_bytes())==digest,name)
    _,kernel=inspect(k)
    check(kernel["padded_sha256"]=="3bd92b33f37d854a6b3aa02e425ffc155069b822ca2505ec80d41be37535c946","tail")
    report=verify(root,mode,"iq2full")
    report.update(release=RELEASE,provenance_verified=False,launch_approved=False,
                  actual_address_simulation=replay,source=str(root))
    check(label.isalnum(),"label")
    out=EVIDENCE/label
    out.mkdir(exist_ok=False)
    if mode=="run":
        data=(root/"y.bin").read_bytes()
        merged=reduce_route(data)
        (out/"slot_order_sum.bin").write_bytes(merged)
        report.update(merged_words=2048,merged_sha256=sha(merged))
    if replay:
        execute(k,a,report["receipt"]["payloads"][1:],out/"address")
    (out/"checked.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipt",type=Path)
    p.add_argument("mode",choices=("audit","run"))
    p.add_argument("label")
    p.add_argument("--receipt-only",action="store_true")
    args=p.parse_args()
    audit(args.receipt,args.mode,args.label,replay=not args.receipt_only)
