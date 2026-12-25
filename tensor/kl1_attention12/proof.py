# SPDX-License-Identifier: Apache-2.0
"""Admit the linked KL1 CL attention image and replay its paths offline."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from operator import add, ge, gt, mul, ne, sub
from pathlib import Path
from struct import pack_into, unpack_from
import sys

from tensor.kl1_flow9.proof import BRANCH, MASK, SCALAR, STACK_TOP, normalize_listing
from tensor.kl1_isa8.admission import admit_linked, decode, require
from .contract import BASES, CLUSTERS, CORES, F32, GROUP_LAYOUTS, QNAN, SLOTS, STRIDE, TILE, U32, WIDTH
from .contract import compare_layout, layout_fixture, layout_spans, physical, validate_addresses


PINS = {
    "source": "d6343ef06baa8f9a5bc19788e586fb3cb44c34dec7730bd1d7c8af46234c809d",
    "bin": "546f13d5f3bca4d15cb00e7d9f1dfd49dbdab3def3526a6565c5fc5aa27a0dc7",
    "elf": "adecdcdeb22240fa183e3f01361d0d251bfaf4f80ff3c122cd358d5a8b0c8e96",
    "ll": "3ab24a9e0c573631a8723c023067bd345da8f1dbae5a1c0c8603770762826eff",
    "asm": "50a9593b4f6c6bca81876143600ffc03e1b55e4ea455fce148691f0d072c2487",
}
QKV_PINS = {
    "source": "b3d64459e477a33a518399d37e7ddd5fab3a2ad11add9deeee561785fcff7334",
    "bin": "af7fd23f30e03b53f6b8b0182de0897a60e6f8907cedabcaa74f789d20a7a2c4",
    "elf": "598121121073ca459d221453afa3a2f029cdb14a00b863aeae5a71dd768a3746",
    "ll": "32fefa3ee193b0bf798591619e6f0ff1ca546a9f5d2a4da69d32c29d033c9d6a",
    "asm": "9b4c779693ee59ab477101c85163675d0cddc0067692fd649c79be09c173639f",
}
GROUP_PINS = {
    "source": "f7fb9f96f8adae7ceb21070a76efacbc99b2f19a4f493feefa04b477e9e92eba",
    "bin": "c52d203a90b1fbd84dc9d005b9da391f77e7e042269c5908300095cb9199fdbc",
    "elf": "ac990b825f21b125ab14806fb7547201a1c632228ce57967a30b337219612513",
    "ll": "033281c257ef8e6843aa9c950ded025e6bbbe189af9b68d4137a205d1d3d851c",
    "asm": "cf7404a10dd93e831a7b9b5de1a75ca44bbcdfc037c0d495b5e127443fafe139",
}
GROUP_ROWS_PINS = {
    "source": "3b3cbb935f7ad2b6f343e70cd1bc09902348713bc562de448a7ef70096565c06",
    "bin": "9aa47ad8856df304fc18dd1165c2c53404613aef7c1e0cf4521ba1debf6fa8b9",
    "elf": "d1b93c9dc5ee7b88ddc3083baa498a313db52fa43b027f7b43ae9945359739a4",
    "ll": "5df6f3d2460680e31eb22b8f3a7792c72af164604c5dfe745d0b90fe8567cb4a",
    "asm": "a786698cf8295cb8e8fc1a1ead701d0f646c77392ba7b9579be04ee1c145d425",
}
GROUP_CODES_PINS = {
    "source": "113449300193883ecad1c274ebda7a54f94bc7aa1c7ca9ba51c6e49599527e53",
    "bin": "893519bb4be1f34df480a4826d74d75a3fdc0f11029136750bac022ee8dab729",
    "elf": "d8bab1186a9a015def298188aca8f467ede5c344e9bfe3a6853f91553b985857",
    "ll": "6659b3bcf989f1ad6934f9998703504e3d2073563467e3f0aa8d7c47b325db30",
    "asm": "32f9669ca810e6074ba59d1ed85f4daae2d7d4c6e9d742a538c164de7a5d9efd",
}
ROWS_COMMON_PIN = "a899493d0cc14b04b38a2f41eb0f55f28b56b6d107003512006bedfa028c864d"
ENTRY = {"split": 4, "qkv": 0x1190, "group": 0x1190, "group_rows": 0x1190, "group_codes": 0x1190}
STACK = {"split": 3840, "qkv": 3840, "group": 3840, "group_rows": 4160, "group_codes": 4096}
DMA = {0x74000000: "l_gm2lm", 0x78000000: "s_lm2gm"}
MEMORY = frozenset(DMA.values())
FLOAT = {"add_s": (0, add), "sub_s": (1, sub), "mul_s": (2, mul), "setgt_s": (7, gt), "setge_s": (8, ge)}
INTEGER = dict(SCALAR, setne=ne, srl=lambda a, b: a >> (b & 31))
KNOWN = {*FLOAT, *INTEGER, *BRANCH, *MEMORY, "cfg_haddr", "mfence", "core_id", "load_param",
         "lw_lm", "sw_lm", "rset", "j", "ret"}


def digest(data):
    return sha256(data).hexdigest()


def instructions(raw, listing, entry, frame):
    code = {}
    for pc, row in decode(raw, listing, section="KERNEL").items():
        op = row["op"]
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(op in KNOWN, f"unreviewed attention op {op} at {pc:#x}")
        require(DMA.get(word & 0xfc000000) == (op if op in MEMORY else None), f"attention raw DMA at {pc:#x}")
        if op in FLOAT:
            require(word & 0xfc0007ff == (0x04000000 | FLOAT[op][0]), f"attention raw FP32 op at {pc:#x}")
        if op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006, f"attention high-address op at {pc:#x}")
        if op == "mfence":
            require(word == 0xfc000002, f"attention fence op at {pc:#x}")
        arguments = row["operands"].partition("<")[0].strip()
        code[pc] = op, tuple(part.strip() for part in arguments.split(",")) if arguments else ()
    require(code[0] == ("j", (str(entry),)) and code[entry + 8] == ("addi", ("sp", "sp", str(-frame))),
            "attention entry or stack frame")
    for pc, (op, args) in code.items():
        if pc >= entry and op in (*BRANCH, "j"):
            require(entry <= pc + int(args[-1], 0) < len(raw), "attention branch leaves the admitted entry")
    return code


def linked(path, layout="split"):
    require(digest(Path(__file__).with_name("attention.xpu").read_bytes()) == PINS["source"], "attention source SHA")
    pins = {"split": PINS, "qkv": QKV_PINS, "group": GROUP_PINS,
            "group_rows": GROUP_ROWS_PINS, "group_codes": GROUP_CODES_PINS}[layout]
    if layout != "split":
        require(digest(Path(__file__).with_name(f"{layout}.xpu").read_bytes()) == pins["source"], "attention wrapper SHA")
    if layout == "group_codes":
        common = Path(__file__).resolve().parent.parent / "kl1_rows12/common.h"
        require(digest(common.read_bytes()) == ROWS_COMMON_PIN, "attention quantizer source SHA")
    a, b = path / "a", path / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "attention requires separate a/b builds")
    builds = []
    for folder in (a, b):
        files = {}
        for ext in ("bin", "elf", "ll", "asm"):
            data = (folder / f"block.{ext}").read_bytes()
            files[ext] = normalize_listing(data) if ext == "asm" else data
            require(digest(files[ext]) == pins[ext], f"attention {folder.name} {ext} SHA")
        listing = files["asm"].decode("ascii")
        identity = admit_linked(files["elf"], listing, image=files["bin"], engine="cl")
        builds.append((files, identity))
    require(builds[0] == builds[1], "attention linked A/B differ")
    files, identity = builds[0]
    return instructions(files["bin"], files["asm"].decode("ascii"), ENTRY[layout], STACK[layout]), identity


class Transfers:
    def __init__(self, bases, inputs, span, *, write_words=WIDTH):
        self.bases, self.inputs = bases, inputs
        self.output = bytearray(span)
        self.write_words = write_words
        self.writers = set()

    def read(self, address, size):
        for base, blob in zip(self.bases[:-1], self.inputs, strict=True):
            offset = address - base
            if 0 <= offset <= len(blob) - size:
                return unpack_from(f"<{size // 4}I", blob, offset)
        raise ValueError("attention DMA exceeds an input view")

    def write(self, address, words):
        offset = address - self.bases[-1]
        size = self.write_words * U32.size
        require(0 <= offset <= len(self.output) - size and offset % size == 0 and len(words) == self.write_words
                and offset not in self.writers, "attention output DMA extent or overlap")
        self.writers.add(offset)
        pack_into(f"<{self.write_words}I", self.output, offset, *words)


def walk(code, fields, bases, cluster, lane, transfer, *, clusters=CLUSTERS, cores=CORES, layout="split"):
    args = (cluster, clusters, cores, *(word for base in bases for word in (base & MASK, base >> 32)), *fields)
    reg, lm, events = {"zero": 0}, {}, []
    pc, high, pending = 0, None, None
    entry, frame = ENTRY[layout], STACK[layout]

    def val(text):
        return reg[text] if text[0].isalpha() else int(text, 0)

    def setreg(dst, value):
        if dst != "zero":
            reg[dst] = value & MASK

    def pointer(text):
        offset, name = text.removesuffix(")").split("(")
        return (int(offset, 0) + val(name)) & MASK

    def local(text):
        address = pointer(text)
        require(STACK_TOP - frame <= address < STACK_TOP and address % 4 == 0, "attention scalar LM extent")
        if pending is not None:
            lo, hi = pending
            require(not lo <= address < hi, "attention LM access before fence")
        return address

    for steps in range(450_000):
        require(pc in code and (pc == 0 or pc >= entry), "attention PC outside linked entry")
        op, operands = code[pc]
        after = pc + 4
        if op == "ret":
            require(pending is None and reg.get("sp") == STACK_TOP, "attention return before retirement")
            return events, steps + 1
        if op in BRANCH:
            if BRANCH[op](val(operands[0]), val(operands[1])):
                after = pc + val(operands[2])
        elif op == "j":
            after = pc + val(operands[0])
        elif op == "load_param":
            offset = val(operands[1])
            require(0 <= offset < len(args), "attention launch parameter extent")
            setreg(operands[0], args[offset])
        elif op == "core_id":
            setreg(operands[0], lane)
        elif op == "lw_lm":
            setreg(operands[0], lm[local(operands[1])])
        elif op == "sw_lm":
            lm[local(operands[1])] = val(operands[0])
        elif op == "cfg_haddr":
            require(pending is None, "attention DMA address changed before fence")
            high = val(operands[0])
        elif op in MEMORY:
            size, scratch, lo = val(operands[0]), val(operands[1]), pointer(operands[2])
            require(pending is None and high is not None and 0 <= high < 16 and size > 0
                    and size % 64 == scratch % 64 == lo % 64 == 0 and lo + size <= 1 << 32
                    and STACK_TOP - frame <= scratch < scratch + size <= STACK_TOP,
                    "attention DMA alignment, fence or LM extent")
            gm = high << 32 | lo
            if op == "l_gm2lm":
                for index, word in enumerate(transfer.read(gm, size)):
                    lm[scratch + index * 4] = word
            else:
                transfer.write(gm, tuple(lm[scratch + i] for i in range(0, size, 4)))
            pending = scratch, scratch + size
            events.append((op, gm, size))
        elif op == "mfence":
            require(pending is not None, "attention fence without pending DMA")
            pending = None
        elif op == "rset":
            require(pc == entry and operands == ("zero",), "attention register reset")
        elif op in FLOAT:
            left, right = (F32.unpack(U32.pack(val(text)))[0] for text in operands[1:])
            result = FLOAT[op][1](left, right)
            setreg(operands[0], result if type(result) is bool else U32.unpack(F32.pack(result))[0])
        elif op == "andi" and operands[0] == "zero" and operands[2] == "0":
            pass
        else:
            left, right = val(operands[1]), val(operands[2])
            if layout == "group_codes" and op in ("sll", "srl", "sra"):
                require(right <= 31, "attention quantizer shift operand exceeds word width")
            setreg(operands[0], INTEGER[op](left, right))
        pc = after
    raise ValueError("attention scalar replay exceeded its bound")


def expected(shape, worker, bases, inputs, layout):
    events = []
    if layout != "split":
        addresses = (bases[0],) * 3
        planes = tuple(role * WIDTH * 4 for role in range(3))
        inputs = inputs * 3
    else:
        addresses = bases[:3]
        planes = (0, 0, 0)

    def valid_row(role, offset):
        return all((x & 0x7fffffff) <= 0x41800000 for x in unpack_from("<32I", inputs[role], offset + planes[role]))

    whole = layout == "group_rows"
    jobs = shape.rows if whole else shape.rows * SLOTS
    for job in range(worker, jobs, CLUSTERS * CORES):
        row, head = (job, 0) if whole else divmod(job, SLOTS)
        query = (row * STRIDE + head * WIDTH) * 4
        if head < shape.heads:
            events.append(("l_gm2lm", addresses[0] + query, WIDTH * 4))
            if valid_row(0, query):
                visible = shape.visible(row)
                for first in range(0, visible, TILE):
                    rows = min(TILE, visible - first)
                    offset = ((shape.first(row) + first) * STRIDE + head * WIDTH) * 4
                    size = ((rows - 1) * STRIDE + WIDTH) * 4
                    events.extend(("l_gm2lm", addresses[role] + planes[role] + offset, size) for role in (1, 2))
                    if not all(valid_row(role, offset + i * STRIDE * 4) for role in (1, 2) for i in range(rows)):
                        break
        events.append(("s_lm2gm", bases[-1] + query, (STRIDE if whole else WIDTH) * F32.size))
    return events


def replay(code, shape, inputs, bases=None, *, layout="split", capture=False):
    if bases is None:
        bases = BASES if layout == "split" else (BASES[0], BASES[-1])
    validate_addresses(shape, bases, layout)
    whole = layout == "group_rows"
    transfer = Transfers(bases, inputs, shape.spans[-1], write_words=STRIDE if whole else WIDTH)
    commands, longest, total = 0, 0, 0
    for cluster in range(CLUSTERS):
        for lane in range(CORES):
            events, steps = walk(code, shape.scalars, bases, cluster, lane, transfer, layout=layout)
            require(events == expected(shape, lane * CLUSTERS + cluster, bases, inputs, layout),
                    f"attention DMA schedule differs for cluster {cluster}, lane {lane}")
            commands += len(events)
            longest = max(longest, steps)
            total += steps
    require(len(transfer.writers) == shape.rows * (1 if whole else SLOTS), "attention output coverage")
    output = bytes(transfer.output)
    result = dict(dma_events=commands, longest_worker_steps=longest, total_steps=total,
                  output_sha256=digest(output), **compare_layout(shape, layout, inputs, output))
    if layout in GROUP_LAYOUTS:
        extent = shape.sequence * STRIDE * F32.size
        result["segment_sha256"] = [digest(output[start:start + extent]) for start in range(0, len(output), extent)]
    return (result, output) if capture else result


def reject_invalid(code, layout):
    shape = physical((1, 1, 0), layout)
    bases = BASES if layout == "split" else (BASES[0], BASES[-1])
    inputs = layout_fixture(shape, layout)
    invalid_heads = {"split": 5, "qkv": 2, "group": 33, "group_rows": 33}[layout]
    invalid = (((0, 1, 0), bases, 4, 16), ((33, 1, 0), bases, 4, 16),
               ((1, 0, 0), bases, 4, 16), ((1, invalid_heads, 0), bases, 4, 16),
               ((1, 1, 2), bases, 4, 16), (shape.scalars, (bases[0] + 4, *bases[1:]), 4, 16),
               (shape.scalars, (*bases[:-1], 0x4ffffffc0), 4, 16),
               (shape.scalars, bases, 1, 16), (shape.scalars, bases, 4, 8))
    if layout in GROUP_LAYOUTS:
        invalid += (((17, 2, 0), bases, 4, 16),)
    for fields, bases, clusters, cores in invalid:
        transfer = Transfers(bases, inputs, shape.spans[-1])
        events, _ = walk(code, fields, bases, 0, 0, transfer, clusters=clusters, cores=cores, layout=layout)
        require(not events, "invalid attention launch did DMA")
    return len(invalid)


def verify(root, shapes, fixture_kinds=("normal", "poison"), *, layout="split"):
    code, identity = linked(Path(root), layout)
    results = []
    for fields in shapes:
        shape = physical(fields, layout)
        spans = layout_spans(shape, layout)
        outputs = {}
        for kind in fixture_kinds:
            inputs = layout_fixture(shape, layout, kind)
            if layout != "split" and kind == "poison":
                packed = bytearray(inputs[0])
                padding = U32.pack(QNAN) * WIDTH
                for start in range(3 * WIDTH * F32.size, len(packed), STRIDE * F32.size):
                    packed[start:start + len(padding)] = padding
                inputs = (bytes(packed),)
            outputs[kind] = replay(code, shape, inputs, layout=layout)
        if layout in GROUP_LAYOUTS and {"normal", "poison"} <= outputs.keys():
            normal, poison = (outputs[kind]["segment_sha256"] for kind in ("normal", "poison"))
            changed = [b for b, pair in enumerate(zip(normal, poison, strict=True)) if pair[0] != pair[1]]
            require(changed == [shape.batches // 2], "attention poison escaped its segment")
        results.append(dict(shape=shape.scalars, spans=spans, fixtures=outputs))
    require(results, "attention proof needs a launch shape")
    return dict(image_sha256=identity.image_sha256, image_bytes=identity.image_bytes, layout=layout,
                decoded_words=identity.decoded_words, lm_frame=STACK[layout], rejected=reject_invalid(code, layout), runs=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--shape", type=int, nargs=3, action="append", required=True)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--layout", choices=("split", "qkv", *sorted(GROUP_LAYOUTS)), default="split")
    args = parser.parse_args()
    variants = ("normal", "poison", "stress") if args.stress else ("normal", "poison")
    try:
        report = verify(args.build, args.shape, variants, layout=args.layout)
    except (OSError, ValueError, KeyError, IndexError) as error:
        print(f"attention rejected: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
