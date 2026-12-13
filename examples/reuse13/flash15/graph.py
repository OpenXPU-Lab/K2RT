# SPDX-License-Identifier: Apache-2.0
"""Lower a two-block causal Transformer on one resident KL1 owner."""

from dataclasses import dataclass, replace
from hashlib import shake_256
from struct import pack

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait, check_launch
from compiler.v04.packed_math import KERNELS_COMPACT, prepare_weights
from compiler.v04.program import GATHER, ROWS
from examples.reuse13.flash14 import GUARD, compile_graph, configurations, require, spans
from tensor.kl1_flow9.contract import MODE_BITS
from tensor.kl1_rows12.contract import ADD, RELU, RMS, physical


TOKENS, HIDDEN, HEADS, CHANNELS, KEYS, CLASSES = 4, 64, 4, 64, 32, 10
PREFIX = tuple(range(1, TOKENS + 1))
ROW_SIZE = 512
MATRIX = ROW_SIZE * TOKENS
MODE = 16
PROJECTION = KERNELS_COMPACT[tuple(MODE_BITS).index(MODE)]
# Signed coefficients on the 1/1024 lattice, one bias per projected channel.
# Chosen on the CPU fixture to keep every attention requantization at least
# 0.002 away from a half-integer boundary in the FP32 activation domain.
BIAS_CODES = (
    ("f208f10d09fd030af70bf400fefdff0a0df7f30209fef904f8f40ffaf707f500"
     "fe080ef303f4f5f0f50403f1f6010d05fefcf7f10bfcf8fffffef4f7f3f40ef6"
     "0709f707fa02f000090f0400f001f1f8fbfc0806f3f4020d0cf20508fffd0703"
     "f8f7f90e060bf1fa090d08f0f4f10c000fff000ef40b0c0bf8f30af304f0f00f",
     "fe0306f0fcff06020ef0f6f5f7f2030602fbf20806f806f00201ff0ff708060b"
     "0df0f608f5f5fc0f070ff000f808050d0805f908010a0f01fff2090a0b0a0dfa"
     "f3fff0f40f0603020ff3f3ff00f4000af00cf70df1f0f00df705f809070b0dfa"
     "f504fc08f70bf9030ff8faf0080602fff9fafd00f1f40ff002fdf8fb06fbf1f8"),
    ("f7f40309fffb0af3f706f1fd00f4fcf7fcfa02f2f3fe0b06f10ffdff03fa0c05"
     "fb07f0f60d0105070df4f1f50f020d000bfff30604040cfa0c01f6f0ff01f0f6"
     "f2f6f6fff20f08f5f309f4f300f305fa08f70606f909f3f4f3fb09fb0700f006"
     "0604f4f600f307fdf2fe0cfe0c020302020df40c0203f10df00a0f0f0bf9f1f4",
     "07fff100f1fd060909020e0f0f010808f600f502000501010a0d0a0c05f4f108"
     "0bf803fc03060c0bf4f2f4f9fa0ff8010f06f4070b09fdfff400fbf7f00bf30e"
     "090b0004ff0601f8fe0cf5fa0ffcfdf109f804f402f2fb0e04fb0e0bf40709f2"
     "f20ff2f7feff0cf8f5f7f00003f9f4fe010ff306fbfc0bf00d01f6f7f4f20d00"),
)


def pack_spans(args):
    require(args in ((TOKENS,), (KEYS,)), "Flash15 pack shape")
    return MATRIX, MATRIX, HEADS * CHANNELS * args[0] * 2, 64


def split_spans(args):
    require(not args, "Flash15 split shape")
    return 2 * MATRIX, MATRIX, MATRIX


PACK = Kernel(Signature("attention15_pack", ("f32", "f16"), ("row128", "head-major")),
              "k2rt_attention15_pack", (BUFFER,) * 4 + (U32,), 4, 16, ROWS.capabilities, pack_spans)
SPLIT = Kernel(Signature("attention15_split", ("f32",), ("query-major", "row128")),
               "k2rt_attention15_split", (BUFFER,) * 3, 4, 16, ROWS.capabilities, split_spans)


@dataclass(frozen=True)
class Weight:
    k: int
    n: int
    exponent: int
    raw: bytes
    codes: tuple


def weight(name, k, n, exponent):
    values = shake_256(("flash15/weights/" + name).encode()).digest(k * n)
    columns = tuple(tuple(v % 17 - 8 for v in values[i * k:(i + 1) * k]) for i in range(n))
    scale = pack("<e", 2.0 ** exponent)
    raw = b"".join(scale + pack("<32b", *col[i:i + 32]) for col in columns for i in range(0, k, 32))
    return Weight(k, n, exponent, raw, columns)


def input_bytes(variant="base"):
    require(variant in ("base", "early", "late"), "Flash15 unknown input")
    x = shake_256(b"flash15/input").digest(TOKENS * HIDDEN)
    rows = []
    for token in range(TOKENS):
        row = [(code % 127 - 63) / 64 for code in x[token * HIDDEN:(token + 1) * HIDDEN]]
        if (variant, token) in (("early", 0), ("late", TOKENS - 1)):
            row = [-item for item in row]
        rows.append(pack(f"<{HIDDEN}f", *row).ljust(ROW_SIZE, b"\0"))
    return b"".join(rows)


def attention_bias(layer, part):
    codes = bytes.fromhex(BIAS_CODES[layer][part])
    row = pack("<128f", *((value if value < 128 else value - 256) / 1024 for value in codes))
    return row * TOKENS


def network(ops, x):
    for i in range(2):
        def project(label, a, k, n, exponent):
            return ops.project(a, weight(f"{i}/{label}", k, n, exponent))

        skip, codes = ops.rows(x, HIDDEN, -4, flags=RMS)
        parts = tuple(tuple(project(f"{name}{part}", codes, HIDDEN, 128, -9) for part in range(2))
                      for name in ("q", "k", "v"))
        attended = ops.attention(parts)
        merged = tuple(project(f"o{part}",
                               ops.rows(y, 128, -5, residual=ops.constant(attention_bias(i, part)))[1],
                               128, HIDDEN, -10)
                       for part, y in enumerate(attended))
        combined, _ = ops.rows(merged[0], HIDDEN, 0, residual=merged[1])
        skip, codes = ops.rows(combined, HIDDEN, -4, flags=RMS, residual=skip)
        expanded = project("ff1", codes, HIDDEN, 128, -10)
        _, codes = ops.rows(expanded, 128, -5, flags=RELU)
        contracted = project("ff2", codes, 128, HIDDEN, -10)
        x, _ = ops.rows(contracted, HIDDEN, 0, residual=skip)
    _, codes = ops.rows(x, HIDDEN, -4, flags=RMS)
    return ops.gather(ops.project(codes, weight("classifier", HIDDEN, CLASSES, -9)))


@dataclass(frozen=True)
class Region:
    view: View
    initial: bytes
    mutable: bool
    tail: int

    def upload(self):
        return GUARD + self.initial + b"\x6d" * self.tail + GUARD

    def whole(self):
        return replace(self.view, offset=0, size=len(self.initial) + self.tail + 2 * len(GUARD))


class Graph:
    def __init__(self, pd, x, first_slot=0):
        require(type(pd) is int and pd in (0, 1) and len(x) == MATRIX, "Flash15 input or owner")
        self.pd, self.first_slot = pd, first_slot
        self.capacity, self.regions, self.bindings, self.launches = {}, [], {}, []
        self.check_rows, self.check_products, self.check_attention = [], [], []
        self.zero = self.reserve(MATRIX, data=bytes(MATRIX))
        self.input = self.reserve(MATRIX, data=x)
        self.output = network(self, self.input)

    def reserve(self, size, *, data=None, tail=0):
        require(size > 0 and (data is None or len(data) == size), "Flash15 storage extent")
        view = View(self.pd, self.first_slot + len(self.regions), len(GUARD), size)
        region = Region(view, data if data is not None else b"\xa5" * size, data is None, tail)
        self.capacity[self.pd, view.allocation] = region.whole().size
        self.regions.append(region)
        return view

    def constant(self, data):
        return self.reserve(len(data), data=data)

    def add(self, family, kernel, arguments):
        canonical = self.bindings.setdefault(family, kernel)
        require((canonical.symbol, canonical.kinds, canonical.cluster_count, canonical.core_count)
                == (kernel.symbol, kernel.kinds, kernel.cluster_count, kernel.core_count), "Flash15 inconsistent binding")
        launch = Launch(self.pd, canonical, arguments)
        check_launch(launch, canonical, self.capacity)
        self.launches.append(launch)

    def rows(self, source, n, shift, *, flags=0, residual=None):
        shape = physical((TOKENS, n, shift + 32, flags | (ADD if residual is not None else 0)))
        outputs = tuple(self.reserve(count) for count in shape.spans[2:])
        tensors = (source, residual if residual is not None else self.zero, *outputs)
        self.add("rows", ROWS, (*tensors, *shape.scalars))
        self.check_rows.append((shape, tensors))
        return outputs[:2]

    def project(self, activation, weight):
        shard, = prepare_weights(weight.raw, weight.n, weight.k, MODE).shards
        require(shard.kernel_n == 128 and shard.n == weight.n, "Flash15 fixed physical output panel")
        result = self.reserve(MATRIX, tail=(32 - TOKENS) * ROW_SIZE)
        w = self.reserve(len(shard.w), data=bytes(shard.w))
        s = self.reserve(len(shard.scales), data=bytes(shard.scales))
        self.add("compact", PROJECTION, (activation, w, s, result, TOKENS, 128, weight.k // 32, MODE, 1))
        self.check_products.append((activation, weight, result))
        return result

    def attention(self, parts):
        geometry = spans(KEYS, KEYS)
        config, range_config = configurations(KEYS, KEYS)
        mask = pack(f"<{TOKENS * KEYS}f", *(0.0 if pos < limit else float("-inf")
                                             for limit in PREFIX for pos in range(KEYS)))
        constant = dict(cfg=config, rcfg=range_config, mask=mask)
        data = {name: self.reserve(size, data=constant.get(name))
                for name, size in geometry.items() if name not in ("peak_k", "peak_v")}
        records = []
        for name, tensors in zip(("q", "k", "v"), parts, strict=True):
            peak = self.reserve(64)
            self.add("pack", PACK, (*tensors, data[name], peak, TOKENS if name == "q" else KEYS))
            records.append((tensors, data[name], peak))
            if name != "q":
                data["peak_" + name] = replace(peak, size=32)
        bindings, commands = compile_graph(self.pd, data, self.capacity, KEYS, KEYS)
        names = {kernel.symbol: name for name, kernel in bindings.items()}
        for cmd in commands[:-1]:
            self.add(names[cmd.kernel.symbol], cmd.kernel, cmd.arguments)
        halves = self.reserve(MATRIX), self.reserve(MATRIX)
        self.add("split", SPLIT, (data["y"], *halves))
        self.check_attention.append((tuple(records), data["y"], data["ranges"], halves))
        return halves

    def gather(self, source):
        shape = physical((TOKENS, 0, TOKENS, CLASSES), "gather")
        output = self.reserve(shape.spans[1])
        self.add("gather", GATHER, (source, output, *shape.scalars))
        self.check_gather = shape, source, output
        return output

    def schedule(self, fenced):
        if fenced:
            return tuple(op for launch in self.launches for op in (launch, Wait(self.pd)))
        return (*self.launches, Wait(self.pd))
