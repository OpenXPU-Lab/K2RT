"""Native host reference for the common graph. This module loads no backend libraries."""
from fractions import Fraction
from itertools import product
from math import exp, isfinite, ldexp, prod, sqrt
import struct

from .graph import TYPE_BYTES, require


FORMATS = {"i8": "b", "i32": "i", "bf16": "H", "f32": "f"}


def f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError("FP32 overflow") from error


def expand_bf16(word):
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def narrow_bf16(value):
    require(isfinite(value), "nonfinite epilogue output")
    bits, = struct.unpack("<I", struct.pack("<f", value))
    word = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    require(word & 0x7f80 != 0x7f80, "BF16 overflow")
    return word


def fma_f32(a, b, c):
    # Binary32 operands are dyadic fractions. Round their exact fused result once.
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if not exact:
        return a * b + c
    n, d = abs(exact.numerator), exact.denominator
    unit = max(n.bit_length() - d.bit_length() - 23, -149)
    shift = -unit - (d.bit_length() - 1)
    if shift >= 0:
        n <<= shift
        d = 1
    else:
        d = 1 << -shift
    q, r = divmod(n, d)
    q += int(2 * r > d or 2 * r == d and q % 2 == 1)
    rounded = ldexp(q, unit)
    return f32(-rounded if exact < 0 else rounded)


class View:
    def __init__(self, tensor, storage):
        self.tensor = tensor
        self.storage = storage
        self.format = "<" + FORMATS[tensor.dtype]
        self.width = TYPE_BYTES[tensor.dtype]

    def get(self, *coord):
        offset = self.tensor.offset + sum(i * s for i, s in zip(coord, self.tensor.strides))
        return struct.unpack_from(self.format, self.storage, offset * self.width)[0]

    def floating(self, *coord):
        value = self.get(*coord)
        return expand_bf16(value) if self.tensor.dtype == "bf16" else value

    def coords(self):
        return product(*(range(n) for n in self.tensor.shape))

    def dense_bytes(self):
        if self.tensor.layout == "dense":
            start = self.tensor.offset * self.width
            return bytes(memoryview(self.storage)[start:start + self.tensor.bytes])
        data = bytearray(self.tensor.bytes)
        for i, coord in enumerate(self.coords()):
            struct.pack_into(self.format, data, i * self.width, self.get(*coord))
        return bytes(data)


def bind_tensor(name, tensor, blob):
    require(type(blob) is bytes and len(blob) == tensor.span_bytes, f"input byte extent for {name}")
    view = View(tensor, blob)
    if tensor.dtype in ("f32", "bf16"):
        require(all(isfinite(view.floating(*coord)) for coord in view.coords()), f"nonfinite input {name}")
    return view


def bind_inputs(plan, payloads):
    require(payloads.keys() == plan.graph.inputs.keys(), "input set differs from plan")
    return {v: bind_tensor(v, t, payloads[v]) for v, t in plan.graph.inputs.items()}


def requantize(acc, shift):
    require(1 <= shift <= 30, "requantization shift range [1,30]")
    magnitude = (abs(acc) + (1 << (shift - 1))) >> shift
    return max(-128, min(127, -magnitude if acc < 0 else magnitude))


def dequantize(acc, row, column, values):
    row_scale = values[0].get(row)
    weight_scale = values[1].floating(column)
    require(row_scale >= 0 and weight_scale > 0, "invalid epilogue scale")
    require(row_scale != 0 or acc == 0, "nonzero zero-scale accumulator")
    weighted = f32(f32(acc) * weight_scale)
    if len(values) == 3:
        result = fma_f32(weighted, row_scale, values[2].floating(column))
    else:
        result = f32(weighted * row_scale)
    return narrow_bf16(result)


def dot(x, w, row, column, tile):
    k = x.tensor.shape[1]
    return sum(sum(x.get(row, i) * w.get(column, i) for i in range(start, min(start + tile, k)))
               for start in range(0, k, tile))


def select(view, coord):
    shape = view.tensor.shape
    return view.get(*(0 if n == 1 else i for i, n in zip(coord[-len(shape):], shape)))


def write_row_op(op, values, output):
    source = values[0]
    width = source.tensor.shape[-1]
    if op == "rms_norm":
        weights = [values[1].get(k) for k in range(width)]
        epsilon = values[2].get(0)
        require(epsilon > 0, "RMSNorm epsilon must be positive")
    for row, prefix in enumerate(product(*(range(n) for n in source.tensor.shape[:-1]))):
        coords = [(*prefix, k) for k in range(width)]
        x = [source.get(*coord) for coord in coords]
        if op == "softmax":
            keep = [select(values[1], coord) for coord in coords] if len(values) == 2 else [1] * width
            require(all(flag in (0, 1) for flag in keep), "softmax mask must contain only 0 or 1")
            peak = max((v for v, flag in zip(x, keep) if flag), default=0.0)
            numerators = [f32(exp(v - peak)) if flag else 0.0 for v, flag in zip(x, keep)]
            total = 0.0
            for numerator in numerators:
                total = f32(total + numerator)
            result = [f32(v / total) for v in numerators] if total else numerators
        else:
            square_sum = 0.0
            for v in x:
                square_sum = f32(square_sum + f32(v * v))
            scale = f32(1.0 / f32(sqrt(f32(f32(square_sum / width) + epsilon))))
            result = [f32(f32(v * scale) * w) for v, w in zip(x, weights)]
        struct.pack_into(f"<{width}f", output.storage, row * width * output.width, *result)


def evaluate(command, values, output):
    op = command.op
    x = values[0]
    if op in ("softmax", "rms_norm"):
        write_row_op(op, values, output)
        return
    for i, coord in enumerate(output.coords()):
        if command.tile:
            row, col = coord
            value = dot(x, values[1], row, col, command.tile)
            if op == "dot_requantize":
                value = requantize(value, values[2].get(col))
            elif op == "dot_dequantize":
                value = dequantize(value, row, col, values[2:])
        elif op == "requantize":
            value = requantize(x.get(*coord), values[1].get(coord[1]))
        elif op == "dequantize":
            value = dequantize(x.get(*coord), *coord, values[1:])
        elif op == "row_absmax":
            value = max(abs(x.floating(coord[0], k)) for k in range(x.tensor.shape[1]))
        elif op == "row_scale":
            peak = x.get(*coord)
            value = f32(peak / 127.0)
            require(peak >= 0 and (peak == 0 or value != 0), "invalid or underflowing row scale")
        elif op == "quantize":
            peak = values[1].get(coord[0])
            require(peak >= 0, "invalid quantization peak")
            if peak == 0:
                require(x.floating(*coord) == 0, "nonzero zero-peak activation")
                value = 0
            else:
                scaled = f32(x.floating(*coord) * f32(127 / peak))
                value = round(max(-128.0, min(127.0, scaled)))
        elif op == "add":
            value = f32(select(x, coord) + select(values[1], coord))
        elif op == "mul":
            value = f32(select(x, coord) * select(values[1], coord))
        elif op == "relu":
            value = max(0.0, x.get(*coord))
        else:
            raise ValueError(f"unsupported command {op}")
        struct.pack_into(output.format, output.storage, i * output.width, value)


def execute(plan, payloads):
    bindings = bind_inputs(plan, payloads)
    buffers = [bytearray(n) for n in plan.slot_bytes]
    completed, macs = [], 0
    sample_peak = 0

    def lookup(v):
        if v in plan.aliases:
            return View(plan.tensors[v], bindings[plan.aliases[v]].storage)
        return bindings[v]

    for index, cmd in enumerate(plan.commands):
        tensor = plan.tensors[cmd.output]
        output = View(tensor, buffers[plan.slots[cmd.output]])
        evaluate(cmd, [lookup(v) for v in cmd.inputs], output)
        bindings[cmd.output] = output
        active = [v for v, (start, end) in plan.lifetimes.items() if start <= index <= end and v in plan.slots]
        sample_peak = max(sample_peak, sum(plan.slot_bytes[plan.slots[v]] for v in active))
        if cmd.tile:
            macs += prod(tensor.shape) * plan.tensors[cmd.inputs[0]].shape[-1]
        completed.append(cmd.op)
    outputs = {v: lookup(v).dense_bytes() for v in plan.graph.outputs}
    return outputs, {"entry": "native-reference", "target": "host-cpu", "completed_operations": completed,
                     "executed_commands": len(completed), "executed_signed_i8_macs": macs,
                     "host_reference_macs": macs, "device_kernel_launches": 0, "device_h2d_bytes": 0,
                     "device_d2h_bytes": 0, "device_waits": 0, "host_synchronous_invocations": 1,
                     "host_import_copy_bytes": 0, "host_output_materialized_bytes": sum(map(len, outputs.values())),
                     "host_scratch_reserved_bytes": sum(map(len, buffers)),
                     "host_scratch_live_peak_bytes": sample_peak,
                     "host_scratch_scope": "planned tensor slots, excluding Python object and op-local scratch overhead"}
