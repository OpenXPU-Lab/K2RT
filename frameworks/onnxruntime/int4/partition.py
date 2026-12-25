"""Lower one checked standard ONNX integer projection graph to K2RT."""
import argparse
import ctypes as C
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scalar(tensor, dtype):
    require(tensor.data_type == dtype and len(tensor.dims) == 0, "scalar type or rank")
    if dtype in (T.INT4, T.UINT4):
        # ONNX's generic decoder trims a packed array to the logical shape.
        # A single nibble has exactly one serialized byte in this profile.
        if tensor.HasField("raw_data"):
            require(len(tensor.raw_data) == 1 and tensor.raw_data[0] < 16,
                    "noncanonical packed scalar")
        else:
            require(len(tensor.int32_data) == 1 and 0 <= tensor.int32_data[0] < 16,
                    "noncanonical packed scalar")
    elif tensor.HasField("raw_data"):
        require(len(tensor.raw_data) == 4, "invalid scalar storage")
    else:
        require(len(tensor.float_data if dtype == T.FLOAT else tensor.int32_data) == 1,
                "invalid scalar storage")
    return NH.to_array(tensor).item()


def unpack(weight, scale, zero, library):
    signed = weight.data_type == T.INT4
    require(signed or weight.data_type == T.UINT4, "weights must be INT4 or UINT4")
    require(tuple(weight.dims) == (64, 64) and len(weight.raw_data) == 2048, "packed shape")
    require(zero.data_type == weight.data_type, "zero point type")
    z = int(scalar(zero, weight.data_type))
    factor = scalar(scale, T.FLOAT)
    require(np.isfinite(factor) and 1 <= factor <= 255 and factor == int(factor), "exact integer scale")
    output = np.empty((64, 64), dtype=np.int8)
    lib = C.CDLL(str(Path(library).resolve(strict=True)))
    fn = lib.k2rt_unpack_i4
    ptr = C.c_void_p
    fn.argtypes = [C.c_uint32, C.c_uint32, C.c_uint32, C.c_int32, ptr, C.c_uint64,
                   ptr, ptr, C.c_uint64, ptr, C.c_uint64]
    fn.restype = C.c_int32
    rc = fn(64, 64, 64, signed, weight.raw_data, len(weight.raw_data),
            C.byref(C.c_uint8(int(factor))), C.byref(C.c_int8(z)), 1,
            output.ctypes.data, output.nbytes)
    require(rc == 0, f"lossless INT8 expansion rejected ({rc})")
    return output


def partition(model, route, library):
    """Fail closed for dynamic weights, unsupported math, or observed intermediates."""
    require(route in ("native", "hal"), "route")
    require(model.ir_version == 10 and not model.training_info and not model.functions and
            not getattr(model, "configuration", ()) and len(model.opset_import) == 1 and
            model.opset_import[0].domain == "" and model.opset_import[0].version == 21,
            "expected inference-only IR 10 and standard opset 21")
    g = model.graph
    require(len(g.input) == len(g.output) == 1 and not g.sparse_initializer and
            not g.quantization_annotation, "graph signature")
    for value, dtype, dims in [(g.input[0], T.INT8, [1, 64]), (g.output[0], T.INT32, [1, 32])]:
        t = value.type.tensor_type
        require(t.elem_type == dtype and [d.dim_value for d in t.shape.dim] == dims, "boundary shape")
    constants = {t.name: t for t in g.initializer}
    require(len(constants) == len(g.initializer) and g.input[0].name not in constants and
            all(t.data_location == T.DEFAULT and not t.external_data and not t.HasField("segment")
                for t in g.initializer),
            "overridable or external initializer")
    nodes = {n.output[0]: n for n in g.node if len(n.output) == 1}
    require(len(nodes) == len(g.node), "multiple outputs or duplicate values")
    seen, used = set(), set()

    def take(value, op, count, **attributes):
        n = nodes.get(value)
        require(n is not None and n.domain == "" and not n.overload and
                not getattr(n, "device_configurations", ()) and
                n.op_type == op and len(n.input) == count,
                f"expected {op} at {value}")
        require(len(n.attribute) == len(attributes) and
                {a.name: H.get_attribute_value(a) for a in n.attribute} == attributes, f"attributes of {op}")
        seen.add(value)
        return tuple(n.input)

    def const(value):
        require(value in constants, "initializer required")
        used.add(value)
        return constants[value]

    def literal(name, expected):
        require(scalar(const(name), T.INT32) == expected, "integer requantization contract")

    hidden, w2t = take(g.output[0].name, "MatMulInteger", 2)
    w2, = take(w2t, "Transpose", 1, perm=[1, 0])
    clipped, = take(hidden, "Cast", 1, to=T.INT8)
    rounded, lo, hi = take(clipped, "Clip", 3)
    literal(lo, -128)
    literal(hi, 127)
    sign, mag = take(rounded, "Mul", 2)
    first, = take(sign, "Sign", 1)
    numerator, denom = take(mag, "Div", 2)
    absolute, half = take(numerator, "Add", 2)
    require(take(absolute, "Abs", 1) == (first,), "different signed reduction")
    literal(half, 8)
    literal(denom, 16)
    x, w1t = take(first, "MatMulInteger", 2)
    require(x == g.input[0].name, "input boundary")
    dense, = take(w1t, "Transpose", 1, perm=[1, 0])
    dequant, = take(dense, "Cast", 1, to=T.INT8)
    packed, scale, zero = take(dequant, "DequantizeLinear", 3)
    require(seen == set(nodes), "unrecognized nodes or disconnected computation")
    weights, factor, z, head = (const(name) for name in (packed, scale, zero, w2))
    require(used == set(constants), "unused initializer")
    require(tuple(head.dims) == (32, 64) and head.data_type == T.INT8, "head metadata")
    if head.HasField("raw_data"):
        require(len(head.raw_data) == 2048, "head storage size")
    else:
        require(len(head.int32_data) == 2048 and all(-128 <= v <= 127 for v in head.int32_data),
                "head typed storage")
    # Check inferred intermediate types and shapes too. Do this only after
    # excluding external data and unsupported graph structures.
    onnx.checker.check_model(model, full_check=True)
    a = unpack(weights, factor, z, library)
    b = NH.to_array(head)
    require(b.shape == (32,64) and b.dtype == np.int8, "head shape or dtype")
    taken = {x, g.output[0].name}
    def fresh(stem):
        while stem in taken:
            stem += "_"
        taken.add(stem)
        return stem
    p, shift, q = [fresh(s) for s in ("k2rt_weight", "k2rt_shift", "k2rt_head")]
    inputs = [NH.from_array(a,p), NH.from_array(np.full(64,4,np.uint8),shift), NH.from_array(b,q)]
    node = H.make_node("QuantProjection",[x,p,shift,q],[g.output[0].name],
                       domain="org.openxpu.k2rt", hal=int(route=="hal"))
    projected = H.make_model(H.make_graph([node],g.name,[g.input[0]],[g.output[0]],inputs),
                             opset_imports=[H.make_opsetid("",21),H.make_opsetid("org.openxpu.k2rt",1)],
                             ir_version=10)
    onnx.checker.check_model(projected)
    return projected


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("route",choices=("native","hal"))
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    onnx.save(partition(onnx.load(args.model,load_external_data=False),args.route,args.library),args.output)

