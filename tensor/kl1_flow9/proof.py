# SPDX-License-Identifier: Apache-2.0
"""Offline, shape-specific proof for the ordered KL1 column pipeline."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from operator import add, and_, eq, gt, lt, mul, ne, or_, sub
from pathlib import Path
import re

from tensor.kl1_isa8.admission import admit_linked, decode, require
from .contract import CLUSTERS, CORES, IMAGE_SHA256, scale_bytes, spans


MASK = 0xffffffff
ONE = 0x3f800000
STACK_TOP = 16256
DEFAULT_BASES = (0x101000040, 0x202000080, 0x3030000c0, 0x404000100)
LANE_DELAY = (0, 0, 1, 1, 2, 3, 4, 5)
ASM_BANNER = re.compile(rb"(?m)^[^\t\r\n]*block\.elf:(?=\tfile format ELF32-xpu$)")
CANONICAL_BANNER = b"/out/a/block.elf:"
MAC_MASK, SELECTOR_MASK = 0xfc00003f, 0x000007c0
MAC_OPCODE = {0xe0000003: "mm", 0xe0000004: "mm_acc", 0xfc000018: "mm_cfg"}
MAC_NAMES = frozenset(MAC_OPCODE.values())


@dataclass(frozen=True)
class BuildIdentity:
    source: str
    source_sha256: str
    image_sha256: str
    elf_sha256: str
    ir_sha256: str
    listing_sha256: str


BUILDS = {
    "f16": BuildIdentity(
        "stages.xpu",
        "8c22c4a7e7af1226e45c275d9823e9eb7366afb5a31fd11f21fa6a794357c963",
        IMAGE_SHA256,
        "f71b9b99d282c13d4a5d536eaa58a7d47da50472d5936ba5bfe8e03f7df9a1de",
        "deefac0ab00306d17502449aed5802743dfb27d56a7d8fe0514901a37c460efe",
        "a0d58c807f1e5a8d24afbf8343000567ccac5e3569ec608fa3c7c999e640d2ad",
    ),
    "f32": BuildIdentity(
        "stages_f32.xpu",
        "852229102bd715b422d24e9e75259c948af5b9d117a4ffab53aab297fa9a93bc",
        "6479d9524ad49e7e918aba1330424198f489920eb8a5e77c0b7800889476b1d4",
        "3bd807fc16baaab6996886b0c7099e759e01924ae208b80d6a1ccf5b73a33b23",
        "c70a4ec7167994b42e7cecf6d64a9af8098f3e7b536675c534085923af163d31",
        "006f4d145481301046fd595728ebdb56293b019b1898438a4cf49d7764846578",
    ),
    "compact": BuildIdentity(
        "stages_compact.xpu",
        "36702f903290e2f5f7e91a6011f80bb984ecf40dcf63e312fb9422e238a1bdcb",
        "6198f352385922764f54504f459a25755d110142642f0078732e75676d7e672d",
        "6546f4255f7a92b2aff840bfcd730b9d84f37cda1f570b3bb4bf9ac789eb0e8b",
        "f57543d9cc02e5ee0152f916bff36c5ce3004fd61e5be2eee15530eb5b1a67e8",
        "b1cd23a528c267a72e85a70c3bfe78cf7ce98b5085b8d6a9f064e10c1a44dc4c",
    ),
}


def digest(data):
    return sha256(data).hexdigest()


def normalize_listing(data):
    canonical, count = ASM_BANNER.subn(CANONICAL_BANNER, data)
    require(count == 1, "expected one ELF32-xpu decoder banner")
    return canonical


def load_build(folder, identity):
    elf, image, ir, raw_listing = ((folder / f"block.{ext}").read_bytes() for ext in ("elf", "bin", "ll", "asm"))
    normalized = normalize_listing(raw_listing)
    actual = (digest(elf), digest(image), digest(ir), digest(normalized))
    expected = (identity.elf_sha256, identity.image_sha256, identity.ir_sha256, identity.listing_sha256)
    for value, pin, label in zip(actual, expected, ("linked ELF", "raw image", "LLVM IR", "decoded listing"), strict=True):
        require(value == pin, f"{folder.name}: {label} SHA-256 differs from the reviewed build")
    listing = normalized.decode("ascii")
    result = admit_linked(elf, listing, image=image)
    return (elf, image, ir, listing), result, digest(raw_listing)


def require_mac_words(decoded):
    modes = set()
    for pc, row in decoded.items():
        op = row["op"]
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        encoded = MAC_OPCODE.get(word & MAC_MASK)
        require(encoded == (op if op in MAC_NAMES else None), f"MAC opcode disagrees with listing at {pc:#x}")
        if encoded is None:
            continue
        selector = int(row["operands"].rsplit(",", 1)[-1].strip(), 0)
        require((word & SELECTOR_MASK) >> 6 == selector, f"MAC selector disagrees with listing at {pc:#x}")
        if encoded == "mm":
            require(selector in (16, 18, 19), "unexpected ordered-flow MAC mode")
            modes.add(selector)
        else:
            require(encoded == "mm_cfg" and selector in (0, 1, 2), "unexpected MAC configuration or accumulation")
    require(modes == {16, 18, 19}, "incomplete ordered-flow MAC modes")


def signed(word):
    return word if word <= 0x7fffffff else word - (1 << 32)


def shift_left(a, b):
    return a << (b & 31)


SCALAR = {
    "addi": add, "add": add, "sub": sub, "mul": mul, "andi": and_, "and": and_, "or": or_, "ori": or_,
    "slli": shift_left, "sll": shift_left, "srli": lambda a, b: a >> (b & 31),
    "sra": lambda a, b: signed(a) >> (b & 31),
    "seteq": eq, "setgt": lambda a, b: signed(a) > signed(b), "setlt": lambda a, b: signed(a) < signed(b),
}
BRANCH = {"beq": eq, "bne": ne, "bgt": lambda a, b: signed(a) > signed(b),
          "blt": lambda a, b: signed(a) < signed(b)}
ENGINES = {
    "ds_cfg": (0, 1), "shuffle_batch": (0,), "shuffle_coa": (0, 1),
    "mm_cfg": (2,), "mm": (2,), "ew_cfg": (3,), "ewcoeff_cfg": (3,),
    "dsmul": (3,), "dsmadd": (3,), "rs_cfg": (4,), "rs_row": (4,),
    "l2_mov_cfg": (5, 6, 7), "l2_mov": (5, 6, 7), "l2_mov_2d_cfg": (7,),
}
KNOWN = {*SCALAR, *BRANCH, *ENGINES, "j", "ret", "load_param", "core_id", "lw_lm", "sw_lm",
         "lock", "xfence", "unlock", "sync", "rset"}


def program(decoded):
    code = {}
    for pc, row in decoded.items():
        op = row["op"]
        require(op in KNOWN, f"unrecognized ordered-flow instruction {op} at {pc:#x}")
        operands = row["operands"].partition("<")[0].strip()
        code[pc] = (op, tuple(value.strip() for value in operands.split(",")) if operands else ())
    op, args = code[12]
    require(op == "addi" and len(args) == 3 and args[:2] == ("sp", "sp"), "fixed flow LM stack setup")
    frame = -int(args[2], 0)
    require(frame == 96, "unexpected flow LM stack frame")
    return code, frame


def walk(code, frame, shape, pointers, cluster, lane, *, clusters=CLUSTERS, cores=CORES,
         scalar=SCALAR, branch=BRANCH, engines=ENGINES):
    params = (cluster, clusters, cores,
              *(word for pointer in pointers for word in (pointer & MASK, pointer >> 32)), *shape)
    registers, local, events = {"zero": 0}, {}, []
    pc, engine, fenced, ew_pending = 0, None, False, False

    def value(name):
        return registers[name] if name[0].isalpha() else int(name, 0)

    def store(name, word):
        if name != "zero":
            registers[name] = word & MASK

    def lm(operand):
        offset, register = operand.removesuffix(")").split("(")
        address = value(register) + int(offset, 0)
        require(STACK_TOP - frame <= address < STACK_TOP and address % 4 == 0, "scalar LM stack extent")
        return address

    for _ in range(500000):
        require(pc in code, f"branch outside linked KERNEL at {pc:#x}")
        op, args = code[pc]
        next_pc = pc + 4
        if op == "ret":
            require(engine is None and registers.get("sp") == STACK_TOP, "return with live engine or stack frame")
            return events
        if op in branch:
            if branch[op](value(args[0]), value(args[1])):
                next_pc = pc + value(args[2])
        elif op == "j":
            next_pc = pc + value(args[0])
        elif op == "load_param":
            index = value(args[1])
            require(0 <= index < len(params), "parameter index outside the ordered flow ABI")
            store(args[0], params[index])
        elif op == "core_id":
            store(args[0], lane)
        elif op == "lw_lm":
            store(args[0], local[lm(args[1])])
        elif op == "sw_lm":
            local[lm(args[1])] = value(args[0])
        elif op == "lock":
            require(engine is None, "nested engine lock")
            engine = value(args[1])
            require(0 <= engine <= 7, "engine lock outside the ordered pipeline")
            fenced = False
        elif op == "xfence":
            require(engine is not None, "fence without an engine lock")
            fenced, ew_pending = True, False
        elif op == "unlock":
            require(engine == value(args[1]) and fenced, "engine unlock before fence or from a different owner")
            engine = None
        elif op in engines:
            require(engine in engines[op], f"{op} outside its engine lock")
            if op in ("dsmul", "dsmadd"):
                require(not ew_pending, "dependent EW command issued before fence")
                ew_pending = True
            events.append((engine, op, tuple(map(value, args))))
            fenced = False
        elif op == "sync":
            require(engine is None, "engine lock held across the cluster barrier")
            events.append(("sync", ()))
        elif op == "rset":
            require(pc == 4 and args == ("zero",), "unexpected register reset")
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            store(args[0], scalar[op](value(args[1]), value(args[2])))
        pc = next_pc
    raise ValueError("ordered flow exceeded its scalar replay bound")


def dma_span(start, size):
    require(type(start) is int and start > 0 and start % 64 == size % 64 == 0 and size > 0
            and start >> 32 == (start + size - 1) >> 32 < 16, "unaligned or cross-aperture GM span")


def pointer_spans(shape, scale_dtype, pointers, *, activation_layout="padded"):
    lengths = spans(shape, scale_dtype=scale_dtype, layout=activation_layout)
    intervals = []
    for pointer, size in zip(pointers, lengths, strict=True):
        dma_span(pointer, size)
        intervals.append((pointer, pointer + size))
    intervals.sort()
    require(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "ordered flow GM spans overlap")
    return lengths


def dma_read(engine, address, size, slot, destination, source):
    dma_span(address, size)
    yield (engine, "l2_mov_cfg", (512 | destination, (address >> 32) | source, 0, 0))
    yield (engine, "l2_mov", (slot, address & MASK, size, 0))


def ds_config(engine, width, dtype):
    for val, selector in ((dtype, 0), (width, 1), (16, 11)):
        yield (engine, "ds_cfg", (val, 0, 0, selector))


def timeline(shape, scale_dtype, pointers, cluster, lane, *, activation_layout="padded"):
    m, n, groups, mode, _ = shape
    ax, ww = (16 if mode == 19 else 32), (32 if mode == 16 else 16)
    sw = scale_bytes(scale_dtype)
    px, pw, ps, py = pointers
    require(groups * 32 * ax <= 65536 and groups * 32 * ww <= 32768 and
            groups * 128 <= 8192 and groups * 128 * m <= 8192, "ordered flow SRAM slot extent")
    if lane == 0:
        step_rows = 4 * ((m + 3) // 4) if activation_layout == "compact" else 32
        loaded = ((groups - 1) * step_rows + 32) * ax
        require(m <= step_rows <= 32 and step_rows * ax % 64 == 0 and
                loaded == spans(shape, scale_dtype=scale_dtype, layout=activation_layout)[0],
                "packed activation stride and DMA extent")
        yield from dma_read(5, px, loaded, 0, 64, 64)
        yield from ds_config(0, ax, 0)
        for group in range(groups):
            source, target = group * step_rows * ax, group * 32 * ax
            require(source + 32 * ax <= loaded and target + 32 * ax <= 65536, "activation DS window exceeds L2 or L1D")
            yield (0, "shuffle_batch", (ax, source, target, 1))
            yield (0, "shuffle_batch", (ax, source + 16 * ax, target + 1, 1))

    tiles = n // 128
    for step in range(tiles + 5):
        yield ("sync", ())
        tile = step - LANE_DELAY[lane]
        if not 0 <= tile < tiles:
            continue
        col = cluster * 32 + tile * 128
        weight_slot = (tile % 2) * 32768
        product_slot = (tile % 2) * 8192
        scale_slot = 16384 + (tile % 3) * 8192
        output_slot = (tile % 2) * 4096
        if lane == 0:
            yield from dma_read(5, pw + col * groups * ww, groups * ww * 32, weight_slot, 64, 64)
        elif lane == 1:
            yield from dma_read(6, ps + col * groups * sw, groups * 32 * sw,
                                product_slot, 256, 16 if sw == 2 else 0)
        elif lane == 2:
            yield from ds_config(0, 32, 0)
            for bank in range(2):
                yield (0, "shuffle_coa", (groups * ww, weight_slot + 16 * bank, weight_slot + bank, 2))
        elif lane == 3:
            yield from ds_config(1, 32, 2)
            for group in range(groups):
                for row in range(m):
                    for bank in range(2):
                        source = product_slot + group * 128 + bank * 64
                        target = scale_slot + (2 * group * m + bank * m + row) * 64
                        yield (1, "shuffle_coa", (1, source, target, 4))
        elif lane == 4:
            for cfg in ((0, 1, 0, 2), (0, ONE, 0, 1), (m, 32, m, 0)):
                yield (2, "mm_cfg", cfg)
            for group in range(groups):
                yield (2, "mm", (product_slot + group * m * 128, group * ax * 32,
                                 weight_slot + group * ww * 32, mode))
        elif lane == 5:
            for val, selector in ((0, 10), (0, 0), (16, 1), (2 * groups * m, 2)):
                yield (3, "ew_cfg", (val, 0, 0, selector))
            temp = 40960
            yield (3, "ewcoeff_cfg", (0, 0, ONE, 0))
            yield (3, "dsmul", (temp, product_slot, scale_slot, 1))
            yield (3, "ewcoeff_cfg", (ONE, ONE, 0, 0))
            yield (3, "ew_cfg", (2 * m, 0, 0, 2))
            for group in range(1, groups):
                yield (3, "dsmadd", (temp, temp, temp + 128 * m * group, 1))
            yield (3, "ew_cfg", (2 * m, 0, 0, 2))
            yield (3, "ewcoeff_cfg", (ONE, 0, 0, 0))
            yield (3, "dsmadd", (output_slot, temp, temp, 0))
        elif lane == 6:
            yield (4, "rs_cfg", (0, 1, 2, 1))
            yield (4, "rs_cfg", (0, m, 0, 3))
            yield (4, "rs_row", (16, output_slot, output_slot, 16))
            yield (4, "rs_row", (16, output_slot + m * 64, output_slot + 64, 16))
        else:
            address = py + col * 4
            dma_span(address, (m - 1) * n * 4 + 128)
            yield (7, "l2_mov_cfg", (address >> 32, 256, 0, 0))
            yield (7, "l2_mov_2d_cfg", (n * 4, 128, m, 0))
            yield (7, "l2_mov", (address & MASK, output_slot, 128, 4))
    yield ("sync", ())


def replay(code, frame, shape, scale_dtype, pointers, *, activation_layout="padded"):
    lengths = pointer_spans(shape, scale_dtype, pointers, activation_layout=activation_layout)
    events = scales = 0
    for cluster in range(CLUSTERS):
        for lane in range(CORES):
            actual = walk(code, frame, shape, pointers, cluster, lane)
            expected = list(timeline(shape, scale_dtype, pointers, cluster, lane, activation_layout=activation_layout))
            label = f"{shape}, cluster {cluster}, lane {lane}"
            require(len(actual) == len(expected), f"{label}: command count differs")
            for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
                require(a == b, f"{label}, command {index}: {a} differs from {b}")
            events += len(actual)
            scales += sum(entry[0] == 6 for entry in actual)
    return dict(shape=shape, pointer_spans=lengths, events=events, scale_dma_events=scales)


def verify(first, second, scale_dtype, shapes, pointers=DEFAULT_BASES, *, activation_layout="padded"):
    """Check local dual-build files, decode their ELF and prove each launch."""
    scale_bytes(scale_dtype)
    shapes, pointers = tuple(map(tuple, shapes)), tuple(pointers)
    require(shapes, "at least one physical shape is required")
    for shape in shapes:
        pointer_spans(shape, scale_dtype, pointers, activation_layout=activation_layout)
    identity = BUILDS["compact" if activation_layout == "compact" else scale_dtype]
    local_source = Path(__file__).with_name(identity.source)
    require(digest(local_source.read_bytes()) == identity.source_sha256, "source SHA-256 differs from the reviewed build")
    first, second = Path(first), Path(second)
    require(first.is_dir() and second.is_dir() and not first.samefile(second), "distinct build directories required")
    a, a_proof, a_listing = load_build(first, identity)
    b, b_proof, b_listing = load_build(second, identity)
    require(a == b and a_proof == b_proof, "independent linked builds differ")
    _, image, _, listing = a
    decoded = decode(image, listing, section="KERNEL")
    require_mac_words(decoded)
    code, frame = program(decoded)
    return dict(schema=1, scope="ordered_kl1_static_image", scale_dtype=scale_dtype, activation_layout=activation_layout,
                identity=asdict(identity), raw_listing_sha256=[a_listing, b_listing],
                decoded_words=a_proof.decoded_words, image_bytes=a_proof.image_bytes,
                clusters=CLUSTERS, cores=CORES, lm_stack_bytes=frame, pointer_bases=pointers,
                shapes=[replay(code, frame, shape, scale_dtype, pointers, activation_layout=activation_layout)
                        for shape in shapes])
