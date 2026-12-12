"""Check K2RT's ORT custom op with two live sessions and the trained digits model."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH
import onnxruntime as ort

DOMAIN = "org.openxpu.k2rt"
NAMES = ("x","w1","shifts","w2")
DTYPES = (np.int8,np.int8,np.uint8,np.int8)
SHAPES = ((1,64),(64,64),(64,),(32,64))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def model(route, weights, wrong_shape=False):
    # Weights are frozen initializers. The session consumes only a pixel row.
    tensors = [NH.from_array(data,name=name) for name,data in weights.items()]
    for name, value in (("starts",0),("ends",10),("axes",1)):
        tensors.append(NH.from_array(np.asarray([value],np.int64),name=name))
    nodes = [
        H.make_node("QuantProjection",list(NAMES),["y"],domain=DOMAIN,hal=route),
        H.make_node("Slice",["y","starts","ends","axes"],["scores"]),
        H.make_node("ArgMax",["scores"],["prediction"],axis=1,keepdims=0),
    ]
    x = H.make_tensor_value_info("x",T.INT8,[2,32] if wrong_shape else [1,64])
    y = H.make_tensor_value_info("y",T.INT32,[1,32])
    label = H.make_tensor_value_info("prediction",T.INT64,[1])
    m = H.make_model(H.make_graph(nodes,"digits",[x],[y,label],tensors),ir_version=9,
                     opset_imports=[H.make_opsetid("",18),H.make_opsetid(DOMAIN,1)])
    onnx.checker.check_model(m)
    return m.SerializeToString()


def open_session(plugin, graph):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.register_custom_ops_library(str(plugin))
    return ort.InferenceSession(graph,options,providers=["CPUExecutionProvider"])


def rejected(call, expected):
    try:
        call()
    except Exception as error:
        require(expected in str(error),f"unexpected failure: {error}")
        print(json.dumps({"expected_error":expected}),flush=True)
        return
    raise RuntimeError(f"expected rejection: {expected}")


def inputs(folder):
    return {name:np.fromfile(folder/(name+".bin"),dtype=dtype).reshape(shape)
            for name,dtype,shape in zip(NAMES,DTYPES,SHAPES)}


def check(args):
    require(ort.__version__=="1.23.2" and onnx.__version__=="1.19.1","unexpected framework version")
    plugin = args.plugin.resolve(strict=True)
    args.out.mkdir(exist_ok=False,parents=True)
    base = inputs(args.fixture/"test-0000")
    weights = {k:v for k,v in base.items() if k!="x"}
    train = json.loads((args.fixture/"training.json").read_text())
    for name,w in weights.items():
        require(sha(w.tobytes())==train["weights"][name+".bin"],"wrong weight: "+name)
    outputs = []
    sessions = {}
    print(json.dumps({"onnx":onnx.__version__,"ort":ort.__version__,"numpy":np.__version__,
                      "plugin_sha256":sha(plugin.read_bytes()),"mode":args.mode}),flush=True)
    for route,index in (("native",0),("hal",1)):
        blob = model(index,weights)
        (args.out/(route+".onnx")).write_bytes(blob)
        sessions[route] = open_session(plugin,blob)
    require(len(sessions)==2,"sessions must coexist")
    if args.mode.startswith("host"):
        mock = os.environ.get("K2RT_HOST_MOCK")
        loaded = {row.split()[-1] for row in Path("/proc/self/maps").read_text().splitlines()
                  if "libxpurt.so" in row}
        require(mock and loaded=={mock},"host checks require only the isolated mock XRE")
    if args.mode=="host-errors":
        require(os.environ.get("K2RT_TEST_FAULT")=="first-arg","host SDK injection is required")
        rejected(lambda:sessions["native"].run(None,{"x":base["x"]}),"k2rt_kl1_run_one returned")
        return
    if args.mode=="host":
        rejected(lambda:open_session(plugin,model(2,weights)),"unknown route")
        bad = dict(weights,shifts=weights["shifts"].copy())
        bad["shifts"][20] = 13
        rejected(lambda:open_session(plugin,model(0,bad)).run(None,{"x":base["x"]}),"invalid shift")
        rejected(lambda:open_session(plugin,model(1,weights,True)).run(
            None,{"x":base["x"].reshape(2,32)}),"unexpected input dimensions")

    def evaluate(route,i):
        folder = args.fixture/f"test-{i:04d}"
        data = inputs(folder)
        require(all(np.array_equal(data[n],weights[n]) for n in weights),"weights changed")
        expected = (folder/"y.expected").read_bytes()
        label = train["device_subset_index_label_pred"][i]
        t = time.perf_counter_ns()
        y,pred = sessions[route].run(None,{"x":data["x"]})
        elapsed = time.perf_counter_ns()-t
        require(y.dtype==np.int32 and y.shape==(1,32) and y.tobytes()==expected,"wrong projection output")
        require(pred.dtype==np.int64 and pred.shape==(1,) and int(pred[0])==label[2]
                and int(np.argmax(y[0,:10]))==label[2],"wrong predicted class")
        name = f"{route}-{i:04d}.bin"
        (args.out/name).write_bytes(y.tobytes())
        row = {"route":route,"fixture":i,"reference_class":label[1],"predicted_class":int(pred[0]),
               "words":32,"sha256":sha(expected),"elapsed_ns":elapsed}
        print(json.dumps(row),flush=True)
        outputs.append(row)

    for i in range(8 if args.mode=="host" else 1):
        for route in ("native","hal"):
            evaluate(route,i)
    del sessions["native"]
    gc.collect()
    if args.mode=="host":
        evaluate("hal",0)
        sessions["native"] = open_session(plugin,model(0,weights))
        del sessions["hal"]
        gc.collect()
        evaluate("native",0)
    sessions.clear()
    gc.collect()
    (args.out/"results.json").write_text(json.dumps(outputs,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("host","host-errors","one"))
    for n in ("plugin","fixture","out"):
        parser.add_argument(n,type=Path)
    check(parser.parse_args())
