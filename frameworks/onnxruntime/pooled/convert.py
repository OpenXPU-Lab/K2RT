"""Replace static symmetric INT8 MatMulInteger nodes in a standard ONNX file."""
import argparse
import copy
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T

DOMAIN = "org.openxpu.k2rt.pool"
CARD_DOMAIN = "org.openxpu.k2rt.card"
SHAPES = {(32,128,128), (128,1024,1024)}  # M,N,K admitted by pooled-fc


def require(condition, message):
    if not condition:
        raise ValueError(message)


def convert(source, pd=None):
    """Convert a flat inference graph or reject it before device initialization."""
    require(pd is None or (type(pd) is int and pd in (0,1)), "PD must be 0 or 1")
    domain,op,attrs=(CARD_DOMAIN,"CardMatMulInteger",{"ordinal":0}) if pd is None else (
        DOMAIN,"PooledMatMulInteger",{"pd":pd})
    require(not source.functions and not source.training_info and
            not source.graph.sparse_initializer, "only flat inference graphs")
    require(all(not op.domain for op in source.opset_import) and
            len(source.opset_import)==1 and 10<=source.opset_import[0].version<=23,
            "expected standard ONNX opset 10..23")
    require(all(not node.domain and not any(a.type in (a.GRAPH,a.GRAPHS) for a in node.attribute)
                for node in source.graph.node), "nested/custom operations unsupported")
    onnx.checker.check_model(source)
    result=copy.deepcopy(source)
    graph=result.graph
    try:
        inferred=onnx.shape_inference.infer_shapes(source,strict_mode=True,check_type=True).graph
    except onnx.shape_inference.InferenceError as exc:
        raise ValueError("inconsistent tensor types or shapes") from exc
    tensors={v.name:v.type.tensor_type for v in [*inferred.input,*inferred.value_info,*inferred.output]}
    variable={v.name for v in graph.input}
    constants={v.name:v for v in graph.initializer if v.name not in variable}
    unused=set()
    count=0
    for node in graph.node:
        if node.op_type!="MatMulInteger":
            continue
        x,w,*zps=node.input
        require(x in tensors and w in constants and x not in constants,"expected dynamic A, constant B")
        a=tensors[x]
        b=constants[w]
        require(a.elem_type==b.data_type==T.INT8 and len(a.shape.dim)==len(b.dims)==2,
                "expected two signed INT8 matrices")
        m,k=(d.dim_value for d in a.shape.dim)
        kb,n=b.dims
        require(k==kb and m>0 and n>0 and 0<k<=4096 and not (m%32 or n%128 or k%128)
                and max(m*k,n*k,m*n)<=2*(2**31-1),"FC shape or element limit")
        if pd is not None:
            require((m,n,k) in SHAPES,"unverified physical FC")
        weight=numpy_helper.to_array(b)
        bound=max(abs(int(weight.min())),abs(int(weight.max())),1)
        require(bound<=127,"B contains -128")
        # The supported INT8 input domain must be exact for every possible X.
        require(k*127*bound<=2**24,"inexact integer bound")
        for key in zps:
            if key:
                require(key in constants and constants[key].data_type==T.INT8 and
                        len(constants[key].dims)==0 and numpy_helper.to_array(constants[key]).item()==0,
                        "zero points must be omitted or scalar signed zero initializers")
                unused.add(key)
        node.CopyFrom(helper.make_node(op,[x,w],list(node.output),
                                       name=node.name,domain=domain,m=m,**attrs))
        count+=1
    require(count,"no MatMulInteger node")
    # Preserve zero points referenced by other operations or graph outputs.
    unused.difference_update(v for node in graph.node for v in node.input)
    unused.difference_update(v.name for v in graph.output)
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in unused:
            del graph.initializer[i]
    result.opset_import.append(helper.make_opsetid(domain,1))
    onnx.checker.check_model(result)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--pd",type=int,choices=(0,1),help="legacy pooled plugin only, default logical card 0")
    args=ap.parse_args()
    onnx.save(convert(onnx.load(args.source),args.pd),args.output)
