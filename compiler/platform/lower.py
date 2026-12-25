"""torch.export ATen -> typed, static SSA -> resident slots or StableHLO."""
from math import prod

CODES = dict(linear=9, bias=13, relu=1, silu=11, mul=3, add=2)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def shape(t):
    import torch
    require(isinstance(t, torch.Tensor) and t.layout == torch.strided and t.dtype == torch.float32
            and t.device.type == "cpu" and not t.is_conj() and not t.is_neg(), "dense FP32 CPU only")
    dims = tuple(t.shape)
    require(1 <= len(dims) <= 2 and all(type(d) is int and d > 0 for d in dims)
            and prod(dims) <= 2**31 - 1, "static vector or matrix required")
    require(t.is_contiguous() and t.storage_offset() == 0, "offset or strided input")
    return dims


def result_shape(op, a, b, dims, params):
    """Infer one result from the already defined values of a resident graph."""
    require(type(a) is int and 0<=a<len(dims) and a not in params and len(dims[a])==2,
            "activation required")
    require(b is None or type(b) is int and 0<=b<len(dims), "undefined operand")
    m, k = out = dims[a]
    if op == "linear":
        require(b in params and len(dims[b]) == 2 and dims[b][1] == k, "weight shape")
        out = (m, dims[b][0])
    elif op == "bias":
        require(b in params and dims[b] in ((k,), (1,k)), "bias shape")
    elif op in ("mul","add"):
        require(b is not None and b not in params and dims[b] == out, "binary shape or operand placement")
    else:
        require(op in ("relu","silu") and b is None, "unary operation")
    require(prod(out) <= 2**31 - 1, "resident graph limit")
    return out


def lower(ep, x):
    """Read node targets by OpOverload identity, never by printed FX code."""
    import torch
    from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
    AT = torch.ops.aten
    ep.validate()
    require(not ep.range_constraints, "dynamic export")
    graph = ep.graph
    graph.lint()
    sig = ep.graph_signature
    require(len(sig.output_specs) == 1 and sig.output_specs[0].kind is OutputKind.USER_OUTPUT
            and isinstance(sig.output_specs[0].arg, TensorArgument), "output signature")
    inputs = [n for n in graph.nodes if n.op == "placeholder"]
    require(len(inputs) == len(sig.input_specs), "input signature")
    ids, dims, args, params, nodes, tensors = {}, [], [], set(), [], []
    for n, spec in zip(inputs, sig.input_specs):
        require(isinstance(spec.arg, TensorArgument) and spec.arg.name == n.name, "tensor input")
        if spec.kind is InputKind.PARAMETER:
            params.add(len(args))
            t = ep.state_dict[spec.target]
        else:
            require(spec.kind is InputKind.USER_INPUT and len(args) == len(params), "one user input")
            t = x
        require(shape(t) == shape(n.meta["val"]), "bound shape mismatch")
        ids[n] = len(args)
        args.append(spec.target)
        dims.append(shape(t))
        tensors.append(t.detach())
    require(len(args) == len(params)+1 and len(dims[-1]) == 2, "one matrix input")

    def emit(op, a, b=None):
        out = result_shape(op,a,b,dims,params)
        require(len(nodes) < 64, "resident graph limit")
        y = len(dims)
        dims.append(out)
        nodes.append(dict(op=op, x=a, w=b, y=y))
        return y

    result = None
    for n in graph.nodes:
        if n.op == "placeholder":
            continue
        if n.op == "output":
            require(len(n.args)==1 and isinstance(n.args[0], tuple) and len(n.args[0])==1
                    and n.args[0][0].name == sig.output_specs[0].arg.name, "single result")
            result = ids[n.args[0][0]]
            continue
        require(n.op == "call_function" and not n.kwargs and n.users, "unsupported or dead call")
        require(all(a is None or (isinstance(a, torch.fx.Node) and a in ids) for a in n.args),
                "unsupported scalar or operand")
        operands = [ids[a] if a is not None else None for a in n.args]
        f = n.target
        if f is AT.linear.default and len(operands) in (2, 3):
            y = emit("linear", *operands[:2])
            if len(operands) == 3 and operands[2] is not None:
                y = emit("bias", y, operands[2])
        elif (f is AT.silu.default or f is AT.relu.default) and len(operands) == 1:
            y = emit("silu" if f is AT.silu.default else "relu", *operands)
        elif f is AT.add.Tensor and len(operands) == 2:
            a, b = operands
            if a in params:
                a, b = b, a
            y = emit("bias" if b in params else "add", a, b)
        elif f is AT.mul.Tensor and len(operands) == 2:
            y = emit("mul", *operands)
        else:
            raise ValueError(f"unsupported operator {f}")
        require(shape(n.meta["val"]) == dims[y], "inferred shape")
        ids[n] = y
    require(nodes and result == len(dims)-1 and all(n.users for n in inputs), "dead input or output")
    return dict(args=args, dims=dims, nodes=nodes, result=result), tensors


def allocate(ir):
    """Input slots live across all repetitions. Reuse only after the final read."""
    nodes, dims = ir["nodes"], ir["dims"]
    last = {ir["result"]: len(nodes)}
    for i, node in enumerate(nodes):
        for v in (node["x"], node["w"]):
            if v is not None:
                last[v] = i
    base = len(ir["args"])
    slots = list(range(base))
    shapes = dims[:base]
    until = [len(nodes)] * base
    for i, node in enumerate(nodes):
        y = node["y"]
        slot = next((s for s in range(base, len(shapes))
                     if shapes[s] == dims[y] and until[s] < i), len(shapes))
        if slot == len(shapes):
            shapes.append(dims[y])
            until.append(None)
        until[slot] = last[y]
        slots.append(slot)
    return dict(slots=slots, shapes=shapes, last=[last[n["y"]] for n in nodes],
                dense_result_bytes=4*sum(map(prod, dims[base:])),
                pooled_result_bytes=4*sum(map(prod, shapes[base:])))


def stablehlo(ir):
    def typ(i):
        return "tensor<" + "x".join(map(str, ir["dims"][i])) + "xf32>"
    params = ", ".join(f"%v{i}: {typ(i)}" for i in range(len(ir["args"])))
    ytype = typ(ir["result"])
    lines = [f"module {{\nfunc.func @forward({params}) -> {ytype} {{"]
    for n in ir["nodes"]:
        a, b, y, op = (n[k] for k in ("x", "w", "y", "op"))
        t = typ(y)
        rhs = f"%v{b}"
        if op == "linear":
            body = (f"dot_general %v{a}, %v{b}, contracting_dims = [1] x [1], "
                    f"precision = [DEFAULT, DEFAULT] : ({typ(a)}, {typ(b)}) -> {t}")
        else:
            if op == "bias":
                rank = len(ir["dims"][b])
                lines.append(f"%r{y} = stablehlo.broadcast_in_dim %v{b}, dims = "
                             f"{[1] if rank == 1 else [0,1]} : ({typ(b)}) -> {t}")
                rhs = f"%r{y}"
            if op == "silu":
                lines.append(f"%r{y} = stablehlo.logistic %v{a} : {t}")
                rhs = f"%r{y}"
            if op == "relu":
                lines.append(f"%r{y} = stablehlo.constant dense<0.0> : {t}")
                rhs = f"%r{y}"
            name = dict(mul="multiply", silu="multiply", add="add", bias="add", relu="maximum")[op]
            body = f"{name} %v{a}, {rhs} : {t}"
        lines.append(f"%v{y} = stablehlo.{body}")
    lines.append(f'return %v{ir["result"]} : {ytype}\n}}\n}}')
    return "\n".join(lines)+"\n"
