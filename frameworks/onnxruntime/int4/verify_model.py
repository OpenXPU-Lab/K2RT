"""Build a standard INT4 ONNX classifier and compare its full official test split."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as H, TensorProto as T, numpy_helper as NH
from partition import partition


def build(fixture):
    w = np.fromfile(fixture/"w1.bin",np.int8).reshape(64,64)
    if set(w.flatten()) != {-38,38}: raise ValueError("fixture identity")
    b = np.fromfile(fixture/"w2.bin",np.int8).reshape(32,64)
    codes = ((w.flatten().astype(np.int32)//38) & 15).astype(np.uint8)
    raw = (codes[::2] | (codes[1::2] << 4)).tobytes()
    weights = H.make_tensor("packed",T.INT4,[64,64],raw,raw=True)
    tensors = [weights,H.make_tensor("zero",T.INT4,[],b"\0",raw=True),
               NH.from_array(np.array(38,np.float32),"scale"), NH.from_array(b,"b")]
    for n,v in [("half",8),("divisor",16),("min",-128),("max",127)]:
        tensors.append(NH.from_array(np.array(v,np.int32),n))
    def node(op, args, output, **kwargs):
        return H.make_node(op,args.split(),[output],**kwargs)
    nodes = [node("DequantizeLinear","packed scale zero","float_w"),
             node("Cast","float_w","w",to=T.INT8), node("Transpose","w","wt",perm=[1,0]),
             node("MatMulInteger","pixels wt","acc"),node("Abs","acc","mag"),
             node("Add","mag half","num"),node("Div","num divisor","floor"),
             node("Sign","acc","sign"),node("Mul","sign floor","rounded"),
             node("Clip","rounded min max","clipped"),node("Cast","clipped","hidden",to=T.INT8),
             node("Transpose","b","bt",perm=[1,0]),node("MatMulInteger","hidden bt","scores")]
    g=H.make_graph(nodes,"integer_digits",[H.make_tensor_value_info("pixels",T.INT8,[1,64])],
                   [H.make_tensor_value_info("scores",T.INT32,[1,32])],tensors)
    return H.make_model(g,opset_imports=[H.make_opsetid("",21)],ir_version=10)


def main(args):
    fixture=args.fixtures/"test-0000"
    graph=build(fixture)
    args.out.mkdir(exist_ok=True,parents=True)
    onnx.save(graph,args.out/"standard.onnx")
    for route in ("native","hal"):
        projected=partition(graph,route,args.lib)
        onnx.save(projected,args.out/(route+".onnx"))
    bad_graphs=[]
    bad=copy.deepcopy(graph)
    bad.graph.node[7].op_type="Abs"
    bad_graphs.append(bad)
    for k,val in [("scale",38.5),("scale",160.),("half",7)]:
        bad=copy.deepcopy(graph)
        init=next(t for t in bad.graph.initializer if t.name==k)
        init.CopyFrom(NH.from_array(np.array(val,dtype=np.float32 if k=="scale" else np.int32),k))
        bad_graphs.append(bad)
    bad=copy.deepcopy(graph)
    bad.graph.output.append(H.make_tensor_value_info("hidden",T.INT8,[1,64]))
    bad_graphs.append(bad)
    for bad in bad_graphs:
        try: partition(bad,"native",args.lib)
        except ValueError: continue
        raise AssertionError("accepted changed program")
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    ref=ort.InferenceSession(graph.SerializeToString(),options,providers=["CPUExecutionProvider"])
    options.register_custom_ops_library(str(args.plugin.resolve()))
    sessions=[ort.InferenceSession(str(args.out/(r+".onnx")),options,providers=["CPUExecutionProvider"])
              for r in ("native","hal")]
    meta=json.loads((args.fixtures/"training.json").read_text())
    assert hashlib.sha256(args.dataset.read_bytes()).hexdigest()==meta["dataset_sha256"]
    with ZipFile(args.dataset) as archive:
        rows=np.loadtxt(archive.open("optdigits.tes"),delimiter=",",dtype=np.int32)
    w1=np.fromfile(fixture/"w1.bin",np.int8).reshape(64,64).astype(np.int32)
    w2=np.fromfile(fixture/"w2.bin",np.int8).reshape(32,64).astype(np.int32)
    acc=rows[:,:64] @ w1.T
    hidden=np.clip(np.sign(acc)*((np.abs(acc)+8)//16),-128,127)
    expected=hidden @ w2.T
    for i,row in enumerate(rows):
        feed={"pixels":row[None,:64].astype(np.int8)}
        np.testing.assert_array_equal(ref.run(None,feed)[0][0],expected[i])
        if i<8:
            for s in sessions: np.testing.assert_array_equal(s.run(None,feed)[0][0],expected[i])
    print(json.dumps(dict(standard_rows=len(rows),scores=int(expected.size),
                          correct=int((expected[:,:10].argmax(axis=1)==rows[:,64]).sum()),
                          score_sha256=hashlib.sha256(expected.astype("<i4").tobytes()).hexdigest(),
                          mock_kl1_rows_per_entry=8,negative_graphs=len(bad_graphs),
                          packed_bytes=2048,expanded_bytes=4096)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("lib","plugin","dataset","fixtures","out"): p.add_argument(n,type=Path)
    main(p.parse_args())

