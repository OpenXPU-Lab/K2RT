"""Lower common typed SSA to linalg and run IREE LLVM CPU local-sync."""
import re
import subprocess

from .graph import Tensor, require
from .reference import bind_inputs


SCALAR = {"i8": "i8", "i32": "i32", "bf16": "i16", "f32": "f32"}


def mlir_type(tensor):
    return "tensor<" + "x".join((*map(str, tensor.shape), SCALAR[tensor.dtype])) + ">"


def affine(rank, axes):
    dims = [f"d{i}" for i in range(rank)]
    return f"affine_map<({','.join(dims)})->({','.join('0' if i is None else dims[i] for i in axes)})>"


def bf16_expand(value, stem):
    return [f"%{stem}w = arith.extui %{value} : i16 to i32",
            f"%{stem}s = arith.shli %{stem}w, %c16 : i32",
            f"%{stem}f = arith.bitcast %{stem}s : i32 to f32"]


def expand_float(tensor, name, stem):
    return (bf16_expand(name, stem), f"%{stem}f") if tensor.dtype == "bf16" else ([], f"%{name}")


def broadcast_map(out, src):
    axes = range(len(out.shape) - len(src.shape), len(out.shape))
    return tuple(None if n == 1 and out.shape[i] != 1 else i for i, n in zip(axes, src.shape))


def expression(node, inputs, output):
    op = node.op
    axes = tuple(range(len(output.shape)))
    common = [axes] * len(inputs)
    if op == "transpose":
        return ([tuple(node.axes.index(j) for j in axes)], 0, [], "%a0")
    if op == "dot_i8":
        return ([(0, 2), (1, 2)], 1,
                ["%x = arith.extsi %a0 : i8 to i32", "%w = arith.extsi %a1 : i8 to i32",
                 "%p = arith.muli %x, %w : i32", "%y = arith.addi %p, %prev : i32"], "%y")
    if op == "requantize":
        return ([axes, (1,)], 0, [
            "%one = arith.constant 1 : i64", "%zero = arith.constant 0 : i64",
            "%low = arith.constant -128 : i64", "%high = arith.constant 127 : i64",
            "%shift = arith.extui %a1 : i8 to i64", "%minusone = arith.subi %shift, %one : i64",
            "%half = arith.shli %one, %minusone : i64", "%x = arith.extsi %a0 : i32 to i64",
            "%neg = arith.subi %zero, %x : i64", "%abs = arith.maxsi %x, %neg : i64",
            "%rounded = arith.addi %abs, %half : i64", "%mag = arith.shrui %rounded, %shift : i64",
            "%negative = arith.cmpi slt, %x, %zero : i64", "%nmag = arith.subi %zero, %mag : i64",
            "%signed = arith.select %negative, %nmag, %mag : i64", "%lo = arith.maxsi %low, %signed : i64",
            "%hi = arith.minsi %high, %lo : i64", "%y = arith.trunci %hi : i64 to i8"], "%y")
    if op == "row_absmax":
        lines, x = expand_float(inputs[0], "a0", "x")
        return ([(0, 1)], 1, ["%c16 = arith.constant 16 : i32", *lines,
                            f"%abs = math.absf {x} : f32", "%y = arith.maximumf %abs, %prev : f32"], "%y")
    if op == "row_scale":
        return (common, 0, ["%max = arith.constant 127.0 : f32", "%y = arith.divf %a0, %max : f32"], "%y")
    if op == "quantize":
        lines, x = expand_float(inputs[0], "a0", "x")
        return ([axes, (0,)], 0, ["%c16 = arith.constant 16 : i32", *lines,
            "%zero = arith.constant 0.0 : f32", "%low = arith.constant -128.0 : f32",
            "%high = arith.constant 127.0 : f32", "%one = arith.constant 1.0 : f32",
            "%allzero = arith.cmpf oeq, %a1, %zero : f32", "%peak = arith.select %allzero, %one, %a1 : f32",
            "%factor = arith.divf %high, %peak : f32", f"%scaled = arith.mulf {x}, %factor : f32",
            "%lo = arith.maximumf %low, %scaled : f32", "%hi = arith.minimumf %high, %lo : f32",
            "%rounded = math.roundeven %hi : f32", "%int = arith.fptosi %rounded : f32 to i8",
            "%z8 = arith.constant 0 : i8", "%y = arith.select %allzero, %z8, %int : i8"], "%y")
    if op == "dequantize":
        lines = ["%c16 = arith.constant 16 : i32", *bf16_expand("a2", "scale"),
                 "%acc = arith.sitofp %a0 : i32 to f32", "%weighted = arith.mulf %acc, %scalef : f32"]
        maps = [axes, (0,), (1,)]
        if len(inputs) == 4:
            maps.append((1,))
            lines += [*bf16_expand("a3", "bias"), "%scaled = math.fma %weighted, %a1, %biasf : f32"]
        else:
            lines += ["%scaled = arith.mulf %weighted, %a1 : f32"]
        lines += ["%bits = arith.bitcast %scaled : f32 to i32", "%lsb0 = arith.shrui %bits, %c16 : i32",
                  "%one = arith.constant 1 : i32", "%base = arith.constant 32767 : i32",
                  "%lsb = arith.andi %lsb0, %one : i32", "%round = arith.addi %base, %lsb : i32",
                  "%sum = arith.addi %bits, %round : i32", "%upper = arith.shrui %sum, %c16 : i32",
                  "%y = arith.trunci %upper : i32 to i16"]
        return (maps, 0, lines, "%y")
    if op in ("add", "mul"):
        maps = [broadcast_map(output, t) for t in inputs]
        return (maps, 0, [f"%y = arith.{op}f %a0, %a1 : f32"], "%y")
    if op == "relu":
        return (common, 0, ["%zero = arith.constant 0.0 : f32", "%y = arith.maximumf %a0, %zero : f32"], "%y")
    raise ValueError(f"unknown IREE operation {op}")


def lower_row_op(emit, op, args, out, dest):
    source = args[0]
    rank = len(out.shape)
    all_axes = tuple(range(rank))
    outer_axes = all_axes[:-1]
    row = Tensor(out.shape[:-1], "f32")
    if op == "rms_norm":
        square = emit([source], [all_axes], row, 1,
                      ["%sq = arith.mulf %a0, %a0 : f32", "%sum = arith.addf %sq, %prev : f32"], "%sum")
        scale = emit([square, args[2]], [outer_axes, (None,)], row, 0,
                     [f"%width = arith.constant {out.shape[-1]}.0 : f32", "%one = arith.constant 1.0 : f32",
                      "%mean = arith.divf %a0, %width : f32", "%var = arith.addf %mean, %a1 : f32",
                      "%sqrt = math.sqrt %var : f32", "%scale = arith.divf %one, %sqrt : f32"], "%scale")
        emit([source, scale, args[1]], [all_axes, outer_axes, (rank - 1,)], out, 0,
             ["%norm = arith.mulf %a0, %a1 : f32", "%y = arith.mulf %norm, %a2 : f32"], "%y", dest)
        return

    masked = len(args) == 2
    mask_maps = [broadcast_map(out, args[1][1])] if masked else []
    body = ["%larger = arith.cmpf ogt, %a0, %prev : f32", "%max = arith.select %larger, %a0, %prev : f32"]
    if masked:
        body += ["%one = arith.constant 1 : i8", "%keep = arith.cmpi eq, %a1, %one : i8",
                 "%max_masked = arith.select %keep, %max, %prev : f32"]
    max_row = emit(args, [all_axes, *mask_maps], row, 1, body, "%max_masked" if masked else "%max",
                   fill="0xFF7FFFFF")
    body = ["%shift = arith.subf %a0, %a1 : f32"]
    if masked:
        body += ["%zero = arith.constant 0.0 : f32", "%one = arith.constant 1 : i8",
                 "%keep = arith.cmpi eq, %a2, %one : i8",
                 "%safe_shift = arith.select %keep, %shift, %zero : f32", "%exp = math.exp %safe_shift : f32",
                 "%exp_masked = arith.select %keep, %exp, %zero : f32"]
    else:
        body += ["%exp = math.exp %shift : f32"]
    nums = emit([source, max_row, *args[1:]], [all_axes, outer_axes, *mask_maps], out, 0, body,
                "%exp_masked" if masked else "%exp")
    sum_row = emit([nums], [all_axes], row, 1, ["%sum = arith.addf %a0, %prev : f32"], "%sum")
    emit([nums, sum_row], [all_axes, outer_axes], out, 0,
         ["%one = arith.constant 1.0 : f32", "%zero = arith.constant 0.0 : f32",
          "%empty = arith.cmpf oeq, %a1, %zero : f32", "%denom = arith.select %empty, %one, %a1 : f32",
          "%y = arith.divf %a0, %denom : f32"], "%y", dest)


def lower(plan):
    names = {name: f"%v{i}" for i, name in enumerate(plan.tensors)}
    tensors = plan.tensors
    outputs = plan.graph.outputs
    names_as_args = ", ".join(f"{names[v]}: {mlir_type(tensors[v])}" for v in plan.graph.inputs)
    return_types = ", ".join(mlir_type(tensors[v]) for v in outputs)
    signature = f"({return_types})" if len(outputs) > 1 else return_types
    lines = ["module {", f"  func.func @forward({names_as_args}) -> {signature} {{"]
    serial = 0

    def emit(bindings, maps, out, reduce, body, result, dest=None, fill=None):
        nonlocal serial
        counter = serial
        serial += 1
        kind = SCALAR[out.dtype]
        rank = len(out.shape)
        if dest is None:
            dest = f"%tmp{counter}"
        maps = [affine(rank + reduce, axes) for axes in [*maps, tuple(range(rank))]]
        iterators = ['"parallel"'] * rank + ['"reduction"'] * reduce
        empty = f"%empty{counter}"
        out_type = mlir_type(out)
        lines.append(f"    {empty} = tensor.empty() : {out_type}")
        init = empty
        if reduce:
            init = f"%init{counter}"
            zero = f"%zero{counter}"
            if fill is None:
                fill = "0.0" if kind == "f32" else "0"
            lines.extend([f"    {zero} = arith.constant {fill} : {kind}",
                          f"    {init} = linalg.fill ins({zero} : {kind}) outs({empty} : {out_type}) -> {out_type}"])
        operands = ", ".join(v for v, _ in bindings)
        args = [tensor for _, tensor in bindings]
        types = ", ".join(map(mlir_type, args))
        block_args = ", ".join([*(f"%a{i}: {SCALAR[t.dtype]}" for i, t in enumerate(args)), f"%prev: {kind}"])
        lines.extend([f"    {dest} = linalg.generic {{indexing_maps=[{','.join(maps)}], "
                      f"iterator_types=[{','.join(iterators)}]}}",
                      f"      ins({operands} : {types}) outs({init} : {out_type}) {{",
                      f"      ^bb0({block_args}):", *(f"        {line}" for line in body),
                      f"        linalg.yield {result} : {kind}", f"      }} -> {out_type}"])
        return dest, out

    for n in plan.graph.nodes:
        out = tensors[n.output]
        args = [(names[v], tensors[v]) for v in n.inputs]
        if n.op in ("softmax", "rms_norm"):
            lower_row_op(emit, n.op, args, out, names[n.output])
        else:
            maps, reduce, body, result = expression(n, [t for _, t in args], out)
            emit(args, maps, out, reduce, body, result, names[n.output])
    return "\n".join([*lines, "    return " + ", ".join(names[v] for v in outputs) + f" : {return_types}", "  }", "}", ""])


def execute(plan, payloads, directory):
    """Run the CPU differential entry on already reference-validated inputs."""
    import iree.runtime as rt
    import numpy as np

    views = bind_inputs(plan, payloads)
    source, stream, vmfb = (directory / file for file in ("module.mlir", "stream.mlir", "cpu.vmfb"))
    source.write_text(lower(plan), encoding="utf-8")
    args = ["iree-compile", "--iree-hal-target-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=generic",
            "--iree-opt-data-tiling=false"]
    with (directory / "compile.log").open("wb") as log:
        subprocess.run([*args, source, "--compile-to=stream", "-o", stream], check=True, stdout=log, stderr=log)
        subprocess.run([*args, stream, "--compile-from=stream", "-o", vmfb], check=True, stdout=log, stderr=log)
    cfg = rt.Config("local-sync")
    module = rt.VmModule.mmap(cfg.vm_instance, str(vmfb))
    context = rt.SystemContext(config=cfg, vm_modules=[module])
    dtypes = {"i8": "i1", "i32": "<i4", "bf16": "<i2", "f32": "<f4"}
    arrays, staging = [], 0
    for v, t in plan.graph.inputs.items():
        if t.layout == "dense":
            offset = t.offset * np.dtype(dtypes[t.dtype]).itemsize
            array = np.frombuffer(payloads[v], dtype=dtypes[t.dtype], offset=offset).reshape(t.shape)
        else:
            array = np.frombuffer(views[v].dense_bytes(), dtype=dtypes[t.dtype]).reshape(t.shape)
            staging += t.bytes
        arrays.append(rt.asdevicearray(cfg.device, array))
    result = context.modules[module.name]["forward"](*arrays)
    outputs = plan.graph.outputs
    result = (result,) if len(outputs) == 1 else result
    require(len(result) == len(outputs), "IREE output arity")
    output_bytes = {}
    for v, device_array in zip(outputs, result):
        t = plan.tensors[v]
        array = device_array.to_host()
        require(array.shape == t.shape and array.dtype == np.dtype(dtypes[t.dtype]), "IREE output type")
        output_bytes[v] = array.tobytes()
    dispatches = len(re.findall(r"\bstream\.cmd\.dispatch\b", stream.read_text(encoding="utf-8")))
    return output_bytes, {"entry": "iree-local-sync", "target": "llvm-cpu", "static_stream_dispatches": dispatches,
                          "compiler": subprocess.check_output(["iree-compile", "--version"], text=True).strip(),
                          "host_synchronous_invocations": 1, "observed_hal_counters": None, "device_waits": 0,
                          "device_kernel_launches": 0, "device_h2d_bytes": 0, "device_d2h_bytes": 0,
                          "iree_cpu_import_payload_bytes": sum(t.bytes for t in plan.graph.inputs.values()),
                          "host_explicit_layout_staging_bytes": staging,
                          "host_output_materialized_bytes": sum(map(len, output_bytes.values())),
                          "host_scratch_live_peak_bytes": None, "host_reference_fallback_macs": 0}
