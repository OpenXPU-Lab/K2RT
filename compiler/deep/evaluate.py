"""Fit a ridge classifier on the official train split; compare three compiled programs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from zipfile import ZipFile
import numpy as np
import iree.runtime as rt

def digest(data):
    return sha256(data).hexdigest()

def load(dataset):
    identity=digest(dataset.read_bytes())
    if identity!="0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0":
        raise ValueError("unexpected Optdigits archive")
    with ZipFile(dataset) as z:
        train,test=[np.loadtxt(z.open("optdigits."+n),delimiter=",",dtype=np.int32) for n in ("tra","tes")]
    assert train.shape==(3823,65) and test.shape==(1797,65)
    return train,test,identity

def project(x,w):
    # Independent integer reference. Signed division rounds ties away from zero.
    v=x.astype(np.int64)@w.astype(np.int64).T
    q=np.where(v>=0,(v+8)//16,-((-v+8)//16))
    return np.clip(q,-128,127).astype(np.int8)

def features(x,weights):
    for w in weights:x=project(x,w)
    return x

def fit(train,depth):
    # Fixed randomized signed Hadamard projections. Scale 8 for the first
    # projection and 2 thereafter. The classifier alone is fitted to labels.
    rng=random.Random(12011)
    weights=[]
    for level in range(depth):
        rows=list(range(64));cols=rows.copy()
        rng.shuffle(rows);rng.shuffle(cols)
        signs=[rng.choice((-1,1)) for _ in range(64)]
        gain=8 if not level else 2
        weights.append(np.asarray([[signs[j]*gain*(-1 if (i&j).bit_count()%2 else 1)
                                    for j in cols] for i in rows],dtype=np.int8))
    h=features(train[:,:64],weights).astype(np.int64)
    targets=np.eye(10,dtype=np.int64)[train[:,64]]
    coeff=np.linalg.solve(h.T@h+1000*np.eye(64),h.T@targets)
    head=np.zeros((32,64),dtype=np.int8)
    head[:10]=np.rint(coeff.T*(126/np.max(np.abs(coeff)))).astype(np.int8)
    return weights,head

def run(module_path,weights,head,test,expected):
    cfg=rt.Config("local-sync")
    vm=rt.VmModule.mmap(cfg.vm_instance,str(module_path))
    ctx=rt.SystemContext(vm_modules=[vm],config=cfg)
    classify=ctx.modules[vm.name]["classify"]
    const=[rt.asdevicearray(cfg.device,x) for x in weights+[np.full(64,4,dtype=np.int8),head]]
    aggregate=sha256()
    for i,x in enumerate(test[:,:64]):
        y=classify(rt.asdevicearray(cfg.device,x.astype(np.int8)),*const).to_host()
        if y.shape!=(32,) or y.dtype!=np.int32 or not np.array_equal(y,expected[i]):
            raise ValueError(f"{module_path} mismatch at test index {i}")
        aggregate.update(y.astype("<i4").tobytes())
    return {"vmfb":digest(module_path.read_bytes()),"outputs":aggregate.hexdigest(),"exact_rows":len(test)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path);parser.add_argument("directory",type=Path)
    a=parser.parse_args()
    base=a.directory
    train,test,identity=load(a.dataset)
    plan=json.loads((base/"plan.json").read_text())
    weights,head=fit(train,plan["depth"])
    h=features(test[:,:64],weights)
    gold=h.astype(np.int64)@head.astype(np.int64).T
    assert np.all((-2**31<=gold)&(gold<2**31))
    reference=gold.astype("<i4").tobytes()
    (base/"reference.i32").write_bytes(reference)
    params=b"".join(w.tobytes() for w in weights)+bytes([4])*64+head.tobytes()
    (base/"parameters.i8").write_bytes(params)
    info={"target":"IREE local-sync CPU","train_rows":len(train),"test_rows":len(test),
          "depth":plan["depth"],"data_sha256":identity,"weights_sha256":digest(params),
          "checked_i32_per_program":int(gold.size),"correct":int(np.count_nonzero(np.argmax(gold[:,:10],axis=1)==test[:,64])),
          "reference":digest(reference),"original_bytes":plan["arena_bytes"],"reused_bytes":plan["reused"]["bytes"],
          "separate_bytes":plan["separate"]["bytes"],"programs":{}}
    for label in ("original","reused","separate"):
        ir=base/(label+".mlir")
        expected=plan["stream_sha256"] if label=="original" else plan[label]["stream_sha256"]
        assert digest(ir.read_bytes())==expected
        res=run(base/(label+".vmfb"),weights,head,test,gold)
        assert res["outputs"]==info["reference"]
        info["programs"][label]=res
    (base/"verified.json").write_text(json.dumps(info,indent=2)+"\n")
    print("PASS",info["depth"],"hidden layers,",info["correct"],"correct;",len(test),"exact rows in all three VMFBs")
if __name__=="__main__":main()
