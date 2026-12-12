# SPDX-License-Identifier: Apache-2.0
"""Replay linked bridge instructions on an independent integer and DMA model."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import ldexp
from operator import ne, xor
from pathlib import Path
import sys

from tensor.kl1_flow9.proof import BRANCH, MASK, SCALAR, STACK_TOP, normalize_listing, signed
from tensor.kl1_isa8.admission import admit_linked, decode, require
from .contract import BASES, CLUSTERS, CORES, DYNAMIC, F32, RELU, U32, input_rows, physical, reference, validate_addresses


HEADER = "a2bdf030b1e4820cc626d07f2033f03fef673051f187e8e9281adfbcd26d3e41"
# Source, raw image, linked ELF, IR and normalized decoder listing.
PINS = {
    "fixed": (
        "5dcd9b60656865bec57066c9f9172224fca700a11d28234c1d13b4061a3f50ec",
        "ff785543b8986606be67c6cdf0e859e90e49a3b23bb1eb39c2f3c331c43add18",
        "63083a827d4759341ba2adadfcbecda85871c9ba2a2c5a4f962e073271b35662",
        "e06fbfb331427e4e1e8ef02ff3f4b8e8839d431faf46f9cb97c63c81d5aa9b1e",
        "40fd1c732e1d70f29e69bd0c1228c4f080f4e730a4d7111b6c3d193f2b5b27d2",
    ),
    "fast": (
        "70a3ba28159380323558e5b3ca1b7d9e710c3d7851dbd4ad4c9778420cf34264",
        "2aa66fce9d8b4e1b654ace2cb8d4a3cc8c4fb77d5846c0e4f990cd0fa7ec629d",
        "e31c2ab1d49c09bfca4d303031ec6d2a0f3c47fb9565cbbb774b824a24728813",
        "b82397b198f56605082d5088f40aa48e29820806a9de9165b16485c842ff4cdd",
        "be2a1eda07710e72c73aa63f3aa9e64688d9d5146ad847f76256fe2107057ee5",
    ),
    "dynamic": (
        "1040a4399988c5cbb9a512047769b7930ba37f18110fd08018f66b553589f4b8",
        "1bd1e3b97abf0fb9fdfac3e80e13376f59ecb81cf3cf177279a8cdf14532b219",
        "162ff35c5e9604f0fbebdb4ff6b68ef26546b49f2daf866e8ce21ac9f0535f1b",
        "0f77c2b49b536cbe95645a18af5fc0b1b8d85015fcfad78123e9961a339db706",
        "4642677ca711938dce772ea42529501e70acae87c930cfac05b22d1b81013465",
    ),
    "dynamic_fast": (
        "a8ca9c2369f58c24f50d348a3780169895c4601fa9cabe06768bcc56aa5f4792",
        "2dcb0f8247f01cbf65a9f569190cc6cb5fc339050c63e7cab664c838d88a240d",
        "5488514862893953f0b7021c1ab0ff014b7daf48b473e3abe712df14ff77477b",
        "d3d546e260a90309b0e7160d6a5d8d02ba3523e233d68e681f9f39c5827bb44a",
        "95dd3014d3e7e35a388c1d636f0c34a6f7636e5cef498b7c73fcae62c85acec7",
    ),
    "dynamic_max": (
        "f7fbc94be32c641dc32a2b34e052de7c712156c1ba189cd749768ce63f414fbf",
        "db7e76e7d9eed720f4d9fd04faf35cb9acb141564a3522ebe22822112cfae967",
        "68edac55c0ff956010726fff10319d51efa4fae32c34fa0b84b4a56169abc4ef",
        "cac046578382a75021410dae0bbe1549d1d3c1bf5e643dba307cb5cb4d06b4ca",
        "294b934b23abe2b445f269e16cb3d71b76ec68ea51138ac70bff1f0744251beb",
    ),
    "rowscale": (
        "1935e69405c50191b09928ef7d6dd0654a7372c36b4baf5a7c51c0ff9d28d9b7",
        "d14106ab5b64de275145d9d925342b4d345e6928473a19bcb4fa7e3d82933665",
        "9cfa8d908b27301ae6685c9d327872659754cd8bbb719a51d3f774a44d94281a",
        "ebdbc7da82c4c2c6390e4b9e4532d98210bbf3cc73623ce13ddd4f38902e6cb2",
        "85f081622143b8b19e85ea243376380f72deb7adc7988ecdcd0cb20faa8b03ad",
    ),
}
STACK = {"fixed": 1344, "fast": 576, "dynamic": 8448,
         "dynamic_fast": 4928, "dynamic_max": 4928, "rowscale": 1216}
DMA = {0x74000000: "l_gm2lm", 0x78000000: "s_lm2gm"}
MEMORY = frozenset(DMA.values())
ALU = dict(SCALAR, setne=ne, xor=xor, srl=lambda a, b: a >> (b & 31),
           max=lambda a, b: max(signed(a), signed(b)))
KNOWN = {*ALU, *BRANCH, *MEMORY, "cfg_haddr", "mfence", "core_id", "load_param",
         "lw_lm", "sw_lm", "rset", "j", "ret", "svmul_s"}


def digest(data):
    return sha256(data).hexdigest()


def instructions(raw, listing, kind):
    decoded = decode(raw, listing, section="KERNEL")
    code = {}
    for pc, row in decoded.items():
        op = row["op"]
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(op in KNOWN, f"unreviewed bridge instruction {op} at {pc:#x}")
        require(DMA.get(word & 0xfc000000) == (op if op in MEMORY else None), f"bridge raw DMA opcode at {pc:#x}")
        if op == "max":
            require(word & 0xfc00003f == 0x12, f"unexpected signed MAX selector at {pc:#x}")
        if op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006, f"unexpected cfg_haddr word at {pc:#x}")
        if op == "mfence":
            require(word == 0xfc000002, f"unexpected mfence word at {pc:#x}")
        if op == "svmul_s":
            require(kind == "rowscale" and word & 0xfc0007ff == 0x0c000000,
                    f"unexpected bridge vector multiply word at {pc:#x}")
        operands = row["operands"].partition("<")[0].strip()
        code[pc] = op, tuple(part.strip() for part in operands.split(",")) if operands else ()
    require(code[12] == ("addi", ("sp", "sp", str(-STACK[kind]))), "bridge stack setup")
    return code


def linked(root, kind):
    source, *pins = PINS[kind]
    paths = Path(__file__).parent
    require(digest((paths / "common.h").read_bytes()) == HEADER and
            digest((paths / f"{kind}.xpu").read_bytes()) == source, "bridge source content differs")
    a, b = root / "a", root / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "bridge requires distinct a/b directories")
    builds = []
    for folder in (a, b):
        raw, elf, ir, listing = ((folder / f"block.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm"))
        normalized = normalize_listing(listing)
        payloads = raw, elf, ir, normalized
        require([digest(x) for x in payloads] == pins, f"bridge {folder.name} build identity differs")
        builds.append((payloads, admit_linked(elf, normalized.decode("ascii"), image=raw, engine="cl")))
    require(builds[0] == builds[1], "bridge linked dual builds differ")
    (raw, _, _, listing), admission = builds[0]
    return instructions(raw, listing.decode("ascii"), kind), admission


class Transfers:
    def __init__(self, shape, bases, rows):
        self.shape, self.bases, self.rows = shape, bases, rows
        self.bytes = [bytearray(size) for size in shape.spans[1:]]
        self.written = set()

    def read(self, address, size):
        offset = address - self.bases[0]
        row, byte = divmod(offset, self.shape.stride * 4)
        require(0 <= row < self.shape.m and byte + size <= self.shape.k * 4, "bridge GM read exceeds logical row")
        return self.rows[row][byte // 4:(byte + size) // 4]

    def write(self, address, values):
        size = len(values) * 4
        for base, buffer in zip(self.bases[1:], self.bytes, strict=True):
            offset = address - base
            if 0 <= offset and offset + size <= len(buffer):
                for i, value in enumerate(values):
                    destination = address + 4 * i
                    require(destination not in self.written, "bridge GM writer overlaps another write")
                    self.written.add(destination)
                    U32.pack_into(buffer, offset + i * 4, value)
                return
        raise ValueError("bridge GM write exceeds packed output or metadata")


def walk(code, frame, scalars, bases, cluster, lane, transfers, *, clusters=CLUSTERS, cores=CORES,
         steps=None, strict_shifts=False):
    parameters = (cluster, clusters, cores, *(piece for b in bases for piece in (b & MASK, b >> 32)), *scalars)
    registers, scratch, events = {"zero": 0}, {}, []
    pc, high, pending = 0, None, None

    def val(text):
        return registers[text] if text[0].isalpha() else int(text, 0)

    def reg(dst, value):
        if dst != "zero":
            registers[dst] = value & MASK

    def address(text):
        offset, base = text.removesuffix(")").split("(")
        return (int(offset, 0) + val(base)) & MASK

    def word_at(text):
        addr = address(text)
        require(STACK_TOP - frame <= addr < STACK_TOP and addr % 4 == 0, "bridge scalar LM extent")
        if pending is not None:
            lo, hi = pending
            require(addr < lo or addr >= hi, "bridge scalar LM access before DMA fence")
        return addr

    for updates in range(2_000_000):
        require(pc in code, "bridge branch outside linked KERNEL")
        op, args = code[pc]
        after = pc + 4
        if op == "ret":
            require(pending is None and registers.get("sp") == STACK_TOP, "bridge return before retirement")
            if steps is not None:
                steps.append(updates + 1)
            return events
        if op in BRANCH:
            after = pc + val(args[2]) if BRANCH[op](val(args[0]), val(args[1])) else after
        elif op == "j":
            after = pc + val(args[0])
        elif op == "load_param":
            index = val(args[1])
            require(0 <= index < len(parameters), "bridge entry parameter extent")
            reg(args[0], parameters[index])
        elif op == "core_id":
            reg(args[0], lane)
        elif op == "lw_lm":
            reg(args[0], scratch[word_at(args[1])])
        elif op == "sw_lm":
            scratch[word_at(args[1])] = val(args[0])
        elif op == "svmul_s":
            dst, factor, src = map(val, args)
            require(pending is None and all(a % 32 == 0 and STACK_TOP - frame <= a < a + 32 <= STACK_TOP
                                           for a in (dst, src)), "row scale vector LM extent or fence")
            scale = F32.unpack(U32.pack(factor))[0]
            for i in range(0, 32, 4):
                value = F32.unpack(U32.pack(scratch[src + i]))[0]
                scratch[dst + i] = U32.unpack(F32.pack(value * scale))[0]
        elif op == "cfg_haddr":
            require(pending is None, "bridge DMA address changed before fence")
            high = val(args[0])
        elif op in MEMORY:
            require(pending is None and high is not None and high < 16, "bridge DMA aliases pending data or high bits")
            size, lm, lo = val(args[0]), val(args[1]), address(args[2])
            require(0 < size and size % 64 == lm % 64 == lo % 64 == 0 and
                    STACK_TOP - frame <= lm < lm + size <= STACK_TOP and lo + size <= 1 << 32,
                    "bridge DMA alignment or extent")
            gm = (high << 32) | lo
            if op == "l_gm2lm":
                for i, value in enumerate(transfers.read(gm, size)):
                    scratch[lm + 4 * i] = value
            else:
                transfers.write(gm, tuple(scratch[lm + i] for i in range(0, size, 4)))
            pending = lm, lm + size
            events.append((op, gm, size))
        elif op == "mfence":
            require(pending is not None, "unexpected bridge memory fence")
            pending = None
        elif op == "rset":
            require(pc == 4 and args == ("zero",), "unexpected bridge register reset")
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            left, right = val(args[1]), val(args[2])
            if strict_shifts and op in ("sll", "srl", "sra"):
                require(right <= 31, f"bridge variable shift exceeds word width at {pc:#x}")
            reg(args[0], ALU[op](left, right))
        pc = after
    raise ValueError("bridge scalar replay exceeded its bound")


def expected(shape, bases, worker, kind):
    x, y, meta = bases
    step = shape.row_bytes
    if kind == "fast":
        grain = 4 if shape.bits == 4 else 2
        pieces = (shape.m + grain - 1) // grain
        group, piece = divmod(worker, pieces)
        if group >= shape.groups:
            return []
        first, end = piece * grain, min((piece + 1) * grain, shape.m)
        tile_rows = shape.q - first if end == shape.m else grain
        reads = [("l_gm2lm", x + (r * shape.stride + group * 32) * 4, 128) for r in range(shape.m)]
        output = [("s_lm2gm", y + (group * shape.pitch + first) * step, tile_rows * step)]
        tail = reads[end:] + [("s_lm2gm", meta + group * 64, 64)] if piece == 0 else []
        return reads[first:end] + output + tail
    if shape.shift is not None:
        if worker >= shape.groups:
            return []
        return [("l_gm2lm", x + (row * shape.stride + worker * 32) * 4, 128) for row in range(shape.m)] + [
            ("s_lm2gm", y + worker * shape.pitch * step, shape.q * step),
            ("s_lm2gm", meta + worker * 64, 64),
        ]
    owns_meta, groups = True, range(shape.groups)
    if kind in ("dynamic_fast", "dynamic_max"):
        job = (worker % CORES) * CLUSTERS + worker // CORES
        width = 4 if shape.groups >= 16 else 2 if shape.groups >= 8 else 1
        slab, part = divmod(job, (shape.groups + width - 1) // width)
        start = slab * 4
        owns_meta = part == 0
        groups = range(part * width, min((part + 1) * width, shape.groups))
    else:
        start = worker * 4
    if start >= shape.m:
        return []
    events = []
    for row in range(start, min(shape.m, start + 4)):
        events.append(("l_gm2lm", x + row * shape.stride * 4, shape.k * 4))
        if owns_meta:
            events.append(("s_lm2gm", meta + row * 64, 64))
    return events + [("s_lm2gm", y + (group * shape.pitch + start) * step, 4 * step)
                     for group in groups]


def replay(code, kind, shape, bases, rows=None):
    validate_addresses(shape, bases)
    count = 0
    payloads, worker_steps = [], []
    fixtures = (input_rows(shape), input_rows(shape, True)) if rows is None else rows
    for index, words in enumerate(fixtures):
        transfers = Transfers(shape, bases, words)
        steps = []
        for cluster in range(CLUSTERS):
            for lane in range(CORES):
                actual = walk(code, STACK[kind], shape.scalars, bases, cluster, lane, transfers,
                              steps=steps, strict_shifts=kind == "dynamic_max")
                wanted = expected(shape, bases, cluster * CORES + lane, kind)
                require(actual == wanted, f"bridge DMA differs for {shape.scalars}, cluster {cluster}, core {lane}")
                count += len(actual)
        got = tuple(map(bytes, transfers.bytes))
        for value, target in zip(got, reference(shape, words), strict=True):
            mismatch = next((i for i, (a, b) in enumerate(zip(value, target, strict=True)) if a != b), None)
            require(mismatch is None, f"bridge {kind} output differs at {mismatch}, fixture={index}, shape={shape.scalars}")
        payloads.append([digest(part) for part in got])
        worker_steps.append(dict(max=max(steps), total=sum(steps)))
    return dict(shape=shape.scalars, spans=shape.spans, dma_events=count, digests=payloads, worker_steps=worker_steps)


def scale_boundary_rows(shape):
    """Make rows around exact quantizer thresholds and in the subnormal range."""
    rail = (1 << (shape.bits - 1)) - 1
    thresholds = [U32.unpack(F32.pack(ldexp(rail + 0.5, scale)))[0]
                  for scale in (-145, -132, -6, 0, 35, 120)]
    peaks = [p + offset for p in (1, rail, 0x007fffff, *thresholds) for offset in (-1, 0, 1)]
    peaks.extend((0, 1, 0x7f7fffff, 0x7f800000, 0x7fc01234))
    require(shape.m == len(peaks), "dynamic scale boundary fixture requires 32 rows")
    result = []
    for r, peak in enumerate(peaks):
        sign = 0x80000000 if r % 7 == 0 or r >= 28 else 0
        row = [0x80000000 if col & 1 else (peak >> (col % 21 + 1)) for col in range(shape.k)]
        row[-1] = peak | sign
        result.append(tuple(row))
    return tuple(result)


def relu_range_rows(shape):
    """Pair subnormal positive peaks with the largest finite negative input."""
    negative = (0xff7fffff, 0xbf800000, 0xff000001, 0x80000001)
    peaks = (1, 0x007fffff)
    require(shape.m == len(peaks) and shape.flags & RELU, "dynamic ReLU range fixture requires two ReLU rows")
    return tuple(tuple(peak if col % 7 == 0 else negative[col % len(negative)] for col in range(shape.k))
                 for peak in peaks)


class ScaleTransfers:
    def __init__(self, shape, bases, poison):
        self.shape, self.bases = shape, bases
        self.x = tuple(tuple(((i * 17 + r * 11) % 8191 - 4095) * 0.03125 for i in range(shape.n))
                       for r in range(shape.m))
        self.factors = tuple((0.03125, 1.5, 7.25, 2.0)[r % 4] for r in range(shape.m))
        self.bad = {0, shape.m - 1} if poison else set()
        self.data = bytearray(shape.spans[-1])
        self.written = set()

    def read(self, address, size):
        x, meta, _ = self.bases
        if meta <= address < meta + self.shape.m * 64:
            offset = address - meta
            require(size == 64 and offset % 64 == 0, "row scale metadata read")
            row = offset // 64
            scale = self.factors[row] if row not in self.bad else 0
            return (U32.unpack(F32.pack(scale))[0], int(row in self.bad), *([0] * 14))
        offset = address - x
        row, col = divmod(offset // 4, self.shape.n)
        require(0 <= row < self.shape.m and offset % 512 == 0 and size == 512 and col + 128 <= self.shape.n,
                "row scale input tile read")
        return tuple(U32.unpack(F32.pack(v))[0] for v in self.x[row][col:col + 128])

    def write(self, address, values):
        offset = address - self.bases[2]
        require(0 <= offset <= len(self.data) - 512 and offset % 512 == 0 and len(values) == 128
                and offset not in self.written, "row scale output tile overlaps or exceeds Y")
        self.written.add(offset)
        for index, word in enumerate(values):
            U32.pack_into(self.data, offset + 4 * index, word)

    def verify(self):
        gold = b"".join(F32.pack(v * self.factors[row] if row not in self.bad else 0.0)
                        for row, values in enumerate(self.x) for v in values)
        require(self.data == gold and len(self.written) * 512 == len(gold), "row scale FP32 result or tile coverage")
        return digest(gold)


def replay_scale(code, shape, bases):
    validate_addresses(shape, bases)
    count, proofs = 0, []
    tiles = shape.n // 128
    for poison in (False, True):
        transfers = ScaleTransfers(shape, bases, poison)
        for cluster in range(CLUSTERS):
            for lane in range(CORES):
                worker = cluster * CORES + lane
                commands = []
                for job in range(worker, shape.m * tiles, 64):
                    row = job // tiles
                    commands.append(("l_gm2lm", bases[1] + row * 64, 64))
                    if row not in transfers.bad:
                        commands.append(("l_gm2lm", bases[0] + job * 512, 512))
                    commands.append(("s_lm2gm", bases[2] + job * 512, 512))
                actual = walk(code, STACK["rowscale"], shape.scalars, bases, cluster, lane, transfers)
                require(actual == commands, f"row scale DMA schedule differs for {shape.scalars}, worker {worker}")
                count += len(actual)
        proofs.append(transfers.verify())
    return dict(shape=shape.scalars, spans=shape.spans, dma_events=count, digests=proofs)


def rejections(code, kind):
    if kind == "rowscale":
        invalid = (((0, 128), BASES, 4, 16), ((1, 129), BASES, 4, 16), ((33, 128), BASES, 4, 16),
                   ((1, 128), (0x1ffffffc0, *BASES[1:]), 4, 16), ((1, 128), BASES, 1, 16))
        for shape, addresses, clusters, cores in invalid:
            transfers = ScaleTransfers(physical((1, 128), kind), addresses, False)
            require(not walk(code, STACK[kind], shape, addresses, 0, 0, transfers, clusters=clusters, cores=cores),
                    "invalid row scale launch issued DMA")
        return len(invalid)
    nominal = (1, 128, 128, 4, 0) if kind in ("fixed", "fast") else (1, 128, 128, 0)
    malformed = [((33, *nominal[1:]), BASES, 4, 16), ((1, 63, *nominal[2:]), BASES, 4, 16),
                 ((1, 128, 129, *nominal[3:]), BASES, 4, 16), ((*nominal[:-1], 8), BASES, 4, 16),
                 (nominal, (BASES[0] + 1, *BASES[1:]), 4, 16), (nominal, (0x1ffffffc0, *BASES[1:]), 4, 16),
                 (nominal, BASES, 4, 8), (nominal, BASES, 1, 16)]
    shape = physical(nominal, kind)
    for scalars, bases, ncl, nco in malformed:
        transfers = Transfers(shape, bases, input_rows(shape))
        require(not walk(code, STACK[kind], scalars, bases, 0, 0, transfers, clusters=ncl, cores=nco),
                "invalid bridge launch issued DMA")
    return len(malformed)


def verify(root, kind, shapes, bases=BASES, *, scale_boundaries=False):
    geometries = tuple(physical(shape, kind) for shape in shapes)
    require(geometries, "bridge proof needs at least one shape")
    code, ident = linked(Path(root), kind)
    runs = [replay_scale(code, shape, bases) if kind == "rowscale" else replay(code, kind, shape, bases)
            for shape in geometries]
    proof = dict(kind=kind, image_sha256=ident.image_sha256, decoded_words=ident.decoded_words,
                 image_bytes=ident.image_bytes, frame=STACK[kind], rejected=rejections(code, kind), runs=runs)
    if scale_boundaries:
        require(kind in DYNAMIC, "scale boundary replay requires a dynamic bridge")
        boundaries = (physical((32, 64, 128, flags), kind) for flags in (0, 3, 6, 7))
        proof["scale_boundaries"] = [replay(code, kind, shape, bases, (scale_boundary_rows(shape),))
                                     for shape in boundaries]
        ranges = (physical((2, 1024, 1152, flags), kind) for flags in (6, 7))
        proof["relu_ranges"] = [replay(code, kind, shape, bases, (relu_range_rows(shape),)) for shape in ranges]
    return proof


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("--kind", choices=tuple(PINS), default="fixed")
    cli.add_argument("--shape", nargs="+", action="append", type=int, required=True)
    cli.add_argument("--scale-boundaries", action="store_true")
    args = cli.parse_args()
    try:
        proof = verify(args.build, args.kind, args.shape, scale_boundaries=args.scale_boundaries)
    except (OSError, ValueError, KeyError, IndexError) as error:
        print(f"bridge rejected: {error}", file=sys.stderr)
        return 1
    print(json.dumps(proof, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
