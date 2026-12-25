"""Export a complete integer classifier using only optdigits.tra for fitting."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import sys
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh

DIGEST="0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"


def export(archive, out):
    if sha256(archive.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("unexpected Optdigits archive")
    with ZipFile(archive) as z:
        train,test=(np.loadtxt(z.open(f"optdigits.{s}"),delimiter=",",dtype=np.int32)
                    for s in ("tra","tes"))
    if train.shape!=(3823,65) or test.shape!=(1797,65):
        raise ValueError("official split required")
    rng=np.random.default_rng(20261211)
    embed=rng.choice([-1,1],(64,1024)).astype(np.int32)
    dense=rng.integers(-7,8,(1024,1024),dtype=np.int8)
    # F64 dot products are exact for the bounded integer operands and sums.
    h1=np.clip(train[:,:64]@embed,0,127)
    projection=h1.astype(np.float64)@dense.astype(np.float64)
    divisor=int(np.ceil(np.quantile(projection,.995)/127))
    z=np.clip(np.floor(projection/divisor),0,127)
    ridge=z.T@z
    ridge.flat[::1025]+=100000
    weights=np.linalg.solve(ridge,z.T@np.eye(10)[train[:,64]])
    head=np.rint(weights*(127/np.max(abs(weights)))).astype(np.int32)
    data=dict(embed=embed,dense=dense,head=head,zero=np.int8(0),lo=np.int32(0),
              hi=np.int32(127),divisor=np.int32(divisor))
    nodes=[
        h.make_node("MatMul",["pixels","embed"],["linear"]),
        h.make_node("Clip",["linear","lo","hi"],["clamped"]),
        h.make_node("Cast",["clamped"],["features"],to=T.INT8),
        h.make_node("MatMulInteger",["features","dense","zero","zero"],["projection"],name="hidden"),
        h.make_node("Div",["projection","divisor"],["scaled"]),
        h.make_node("Clip",["scaled","lo","hi"],["activation"]),
        h.make_node("MatMul",["activation","head"],["scores"])]
    outputs=[h.make_tensor_value_info(n,T.INT8 if n=="features" else T.INT32,[128,10 if n=="scores" else 1024])
             for n in ("features","projection","activation","scores")]
    g=h.make_graph(nodes,"Optdigits-1024",[h.make_tensor_value_info("pixels",T.INT32,[128,64])],
                   outputs,[nh.from_array(np.asarray(v),n) for n,v in data.items()])
    model=h.make_model(g,opset_imports=[h.make_opsetid("",17)],ir_version=10)
    onnx.checker.check_model(model,full_check=True)
    out.mkdir(parents=True,exist_ok=True)
    onnx.save(model,out/"model.onnx")
    test.astype("u1").tofile(out/"input.bin")
    print(json.dumps(dict(dataset=DIGEST,train=3823,calibration="train only, .995-quantile",
                          divisor=divisor,test=1797,seed=20261211,
                          weights={n:sha256(v.tobytes()).hexdigest() for n,v in data.items()})))


if __name__=="__main__":
    export(Path(sys.argv[1]),Path(sys.argv[2]))
