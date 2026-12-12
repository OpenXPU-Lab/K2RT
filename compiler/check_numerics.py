"""CPU differential test of the compiled tensor program against exact integer arithmetic."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import iree.runtime as rt
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("local_cpu_vmfb",type=Path);p.add_argument("dataset",type=Path)
    p.add_argument("fixture",type=Path);p.add_argument("result",type=Path)
    a=p.parse_args()
    with ZipFile(a.dataset) as z:
        rows=np.loadtxt(z.open("optdigits.tes"),delimiter=",",dtype=np.int32)
    assert rows.shape==(1797,65)
    cfg=rt.Config("local-sync")
    module=rt.VmModule.mmap(cfg.vm_instance,str(a.local_cpu_vmfb))
    ctx=rt.SystemContext(vm_modules=[module],config=cfg)
    invoke=ctx.modules[module.name]["classify"]
    def inp(name):return np.fromfile(a.fixture/name,dtype="i1")
    w1=inp("w1.bin").reshape(64,64);w2=inp("w2.bin").reshape(32,64)
    s=inp("shifts.bin")
    assert np.all((s>=4)&(s<=12))
    ws=[rt.asdevicearray(cfg.device,item) for item in (w1,s,w2)]
    scores=rows[:,:64]@w1.astype(np.int32).T
    mag=(np.abs(scores)+(1 << (s.astype(np.int32)-1)))>>s
    h=np.clip(np.sign(scores)*mag,-128,127).astype(np.int32)
    gold=h@w2.astype(np.int32).T
    digest=hashlib.sha256()
    for i,row in enumerate(rows):
        y=invoke(rt.asdevicearray(cfg.device,row[:64].astype(np.int8)),*ws).to_host()
        np.testing.assert_array_equal(y,gold[i])
        digest.update(y.astype("<i4").tobytes())
    result=dict(backend="IREE local-sync CPU",test_rows=len(rows),checked_i32=int(gold.size),
                correct=int(np.sum(np.argmax(gold[:,:10],axis=1)==rows[:,64])),output_sha256=digest.hexdigest())
    a.result.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()

