"""Extract only the pinned TFLM model and run the TFLite reference kernels over all input codes."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np
import tflite
from tflite_runtime.interpreter import Interpreter, OpResolverType

SOURCE = Path(__file__).with_name("hello_world_int8.tflite")
DIGEST = "505ee4fae7fa46ab67bea4c08b4969eb3eb8b9114c50595ec4a29d9a27993202"

def read_model(path):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=DIGEST:
        raise ValueError("unreviewed TFLite model")
    model=tflite.Model.GetRootAsModel(data,0)
    if model.SubgraphsLength()!=1 or model.Subgraphs(0).OperatorsLength()!=3:
        raise ValueError("unexpected topology")
    graph=model.Subgraphs(0)
    it=Interpreter(model_content=data,experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
                   experimental_preserve_all_tensors=True,num_threads=1)
    it.allocate_tensors()
    details={d["index"]:d for d in it.get_tensor_details()}
    layers=[]
    for i,(a,w,b,y,cols,rows) in enumerate([(0,6,5,7,1,16),(7,4,3,8,16,16),(8,2,1,9,16,1)]):
        op=graph.Operators(i)
        if (model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()!=tflite.BuiltinOperator.FULLY_CONNECTED
                or list(op.InputsAsNumpy())!=[a,w,b] or list(op.OutputsAsNumpy())!=[y]):
            raise ValueError("unexpected fully connected signature")
        opts=tflite.FullyConnectedOptions()
        opts.Init(op.BuiltinOptions().Bytes,op.BuiltinOptions().Pos)
        if opts.FusedActivationFunction()!=(tflite.ActivationFunctionType.RELU if i<2 else 0):
            raise ValueError("activation")
        weight,bias=it.get_tensor(w),it.get_tensor(b)
        if weight.shape!=(rows,cols) or weight.dtype!=np.int8 or bias.shape!=(rows,) or bias.dtype!=np.int32:
            raise ValueError("weights")
        (xs,xz),(ws,wz),(ys,yz)=[details[j]["quantization"] for j in (a,w,y)]
        if wz or xz!=-128 or yz!=(-128 if i<2 else 5) or min(xs,ws,ys)<=0:
            raise ValueError("affine quantization")
        fraction,power=math.frexp(xs*ws/ys)
        multiplier=math.floor(fraction*(1<<31)+0.5)
        if not (0<multiplier<1<<31 and -31<power<0):
            raise ValueError("unsupported scaling")
        # Fold the zero point into the constant bias once during import.
        adjusted=bias.astype(np.int64)-xz*weight.astype(np.int64).sum(axis=1)
        if np.max(np.abs(adjusted))+cols*128*128 >= 1<<30:
            raise ValueError("accumulator range")
        layers.append(dict(k=cols,n=rows,weight=weight.T.flatten().tolist(),bias=adjusted.tolist(),
                           m=multiplier,shift=-power,z=yz,relu=i<2))
    return it,layers

def emit(out):
    it,layers=read_model(SOURCE)
    out.mkdir(exist_ok=True,parents=True)
    array=lambda values:"{"+",".join(map(str,values))+"}"
    lines=["/* Derived from TensorFlow Lite Micro hello_world_int8.tflite by The TensorFlow Authors, Apache-2.0. K2RT transposed weights and folded bias corrections. */",
           "static const struct layer layers[3] = {"]
    for l in layers:
        fields=[l[k] for k in ("k","n","m","shift","z")]
        lines.append("    {"+",".join(map(str,fields))+","+array(l["weight"])+","+array(l["bias"])+"},")
    lines.append("};")
    (out/"sine_data.h").write_text("\n".join(lines)+"\n")
    result=bytearray()
    for x in range(-128,128):
        it.set_tensor(0,np.array([[x]],dtype=np.int8))
        it.invoke()
        for tensor in (7,8,9):
            result.extend(it.get_tensor(tensor).tobytes())
    (out/"reference.bin").write_bytes(result)
    summary={"model_sha256":DIGEST,"source_bytes":SOURCE.stat().st_size,"input_count":256,
             "bytes_per_input":33,"reference_sha256":hashlib.sha256(result).hexdigest(),
             "layers":[{k:v for k,v in layer.items() if k not in ("weight","bias")} for layer in layers]}
    (out/"model.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)

if __name__=="__main__":
    emit(Path(sys.argv[1]))
