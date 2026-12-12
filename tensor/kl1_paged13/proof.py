# SPDX-License-Identifier: Apache-2.0
"""Validate independent KL1 builds, then replay scalar instructions and DMA."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from struct import pack_into, unpack_from

from tensor.kl1_attention12.proof import FLOAT, INTEGER, MEMORY, instructions
from tensor.kl1_flow9.proof import BRANCH, MASK, STACK_TOP, normalize_listing
from tensor.kl1_isa8.admission import admit_linked, require
from .contract import F32, HEAD_BYTES, IMAGE_SHA256, LINE_WORDS, MAX_QUERY, PAGE, SLOTS, TILE, U32
from .contract import Shape, compare, input_metadata, make_fixture, oracle, validate_addresses


PINS = {
    "source": "60139d14d2467888c6e681ae8db4e44b0067330b21bcf6a8b66d8a853d403308",
    "bin": IMAGE_SHA256,
    "elf": "7e024b700bf0a096b612857757bcb3c9e4db9425de6726d4b33053bb418a25b7",
    "ll": "3e26c4c18e5d38cac059718212ae08a33234057bb8719d254daa293bba9a4c51",
    "asm": "4fd91418e139d741f322170903fdca472c0f3124f162dabf16a9bccc45e8cd09",
}
ENTRY, FRAME = 4, 2816
BASES = (0x101000040, 0x202000080, 0x3030000c0, 0x404000100, 0x505000140)


def linked(build):
    src = Path(__file__).with_name("paged.xpu")
    require(sha256(src.read_bytes()).hexdigest() == PINS["source"], "paged source identity")
    a, b = build / "a", build / "b"
    require(not a.samefile(b), "paged attention requires independent builds")
    files = []
    for side in (a, b):
        payload = {}
        for ext in ("bin", "elf", "ll", "asm"):
            contents = (side / f"block.{ext}").read_bytes()
            if ext == "asm":
                contents = normalize_listing(contents)
            require(sha256(contents).hexdigest() == PINS[ext], f"paged {side.name}/{ext} identity")
            payload[ext] = contents
        files.append(payload)
    first, second = files
    require(first == second, "paged linked A/B differ")
    raw, asm = first["bin"], first["asm"].decode("ascii")
    identity = admit_linked(first["elf"], asm, image=raw, engine="cl")
    return raw, instructions(raw, asm, ENTRY, FRAME), identity


class Transfers:
    def __init__(self, inputs, bases, output_span):
        self.inputs, self.bases = inputs, bases
        self.output = bytearray(output_span)
        self.writers = set()

    def read(self, address, size):
        for base, data in zip(self.bases[:-1], self.inputs, strict=True):
            offset = address - base
            if 0 <= offset <= len(data) - size:
                return unpack_from(f"<{size // U32.size}I", data, offset)
        raise ValueError(f"paged attention input DMA outside view {address:#x}/{size}")

    def write(self, address, values):
        offset = address - self.bases[-1]
        require(0 <= offset <= len(self.output) - HEAD_BYTES and offset % HEAD_BYTES == 0
                and offset not in self.writers and len(values) == HEAD_BYTES // U32.size,
                "paged attention output DMA extent or overlap")
        self.writers.add(offset)
        pack_into(f"<{len(values)}I", self.output, offset, *values)


def walk(code, fields, bases, cluster, lane, transport, *, clusters=4, cores=16):
    params = (cluster, clusters, cores, *(word for base in bases for word in (base & MASK, base >> 32)), *fields)
    reg, lm, events = {"zero": 0}, {}, []
    pc, high, pending = 0, None, None

    def value(text):
        return reg[text] if text[0].isalpha() else int(text, 0)

    def put(dst, word):
        if dst != "zero":
            reg[dst] = word & MASK

    def address(text):
        offset, name = text.removesuffix(")").split("(")
        return (int(offset, 0) + value(name)) & MASK

    def local(text):
        loc = address(text)
        require(STACK_TOP - FRAME <= loc < STACK_TOP and loc % 4 == 0, "paged attention scalar LM extent")
        require(pending is None or not pending[0] <= loc < pending[1], "paged attention scalar LM before fence")
        return loc

    for steps in range(45_000_000):
        require(pc in code and (pc == 0 or pc >= ENTRY), "paged attention branch outside linked entry")
        op, args = code[pc]
        following = pc + 4
        if op == "ret":
            require(pending is None and reg.get("sp") == STACK_TOP, "paged attention returned before retirement")
            return events, steps + 1
        if op in BRANCH:
            if BRANCH[op](value(args[0]), value(args[1])):
                following = pc + value(args[2])
        elif op == "j":
            following = pc + value(args[0])
        elif op == "load_param":
            offset = value(args[1])
            require(0 <= offset < len(params), "paged attention parameter extent")
            put(args[0], params[offset])
        elif op == "core_id":
            put(args[0], lane)
        elif op == "lw_lm":
            put(args[0], lm[local(args[1])])
        elif op == "sw_lm":
            lm[local(args[1])] = value(args[0])
        elif op == "cfg_haddr":
            require(pending is None, "paged attention changed DMA aperture before fence")
            high = value(args[0])
        elif op in MEMORY:
            size, scratch, low = value(args[0]), value(args[1]), address(args[2])
            require(pending is None and high is not None and 0 <= high < 16
                    and size > 0 and size % 64 == scratch % 64 == low % 64 == 0
                    and low + size <= 1 << 32 and STACK_TOP - FRAME <= scratch < scratch + size <= STACK_TOP,
                    f"paged attention DMA alignment, fence or LM span at {pc:#x}")
            gm = (high << 32) | low
            if op == "l_gm2lm":
                for index, word in enumerate(transport.read(gm, size)):
                    lm[scratch + index * U32.size] = word
            else:
                transport.write(gm, tuple(lm[scratch + i] for i in range(0, size, U32.size)))
            pending = (scratch, scratch + size)
            events.append((op, gm, size))
        elif op == "mfence":
            require(pending is not None, "paged attention fence without DMA")
            pending = None
        elif op == "rset":
            require(pc == ENTRY and args == ("zero",), "paged attention register reset")
        elif op in FLOAT:
            left, right = (F32.unpack(U32.pack(value(arg)))[0] for arg in args[1:])
            result = FLOAT[op][1](left, right)
            put(args[0], result if type(result) is bool else U32.unpack(F32.pack(result))[0])
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            put(args[0], INTEGER[op](value(args[1]), value(args[2])))
        pc = following
    raise ValueError("paged attention worker exceeded the scalar replay bound")


def expected(shape, inputs, bases, worker):
    lengths, pages = input_metadata(shape, inputs)
    q, k, v, meta, y = bases
    events = []

    def read(address, size):
        events.append(("l_gm2lm", address, size))

    def finite(blob, offset):
        return all(word & 0x7fffffff <= 0x41800000 for word in unpack_from("<32I", blob, offset))

    for job in range(worker, shape.queries * SLOTS, 64):
        row, head = divmod(job, SLOTS)
        visible = lengths[row]
        offset = job * HEAD_BYTES
        if head < shape.heads:
            read(meta + (row // LINE_WORDS) * 64, 64)
            if 0 < visible <= shape.context:
                read(q + offset, HEAD_BYTES)
                if finite(inputs[0], offset):
                    for first in range(0, visible, TILE):
                        logical, within = divmod(first, PAGE)
                        physical = pages[logical]
                        if shape.paged and within == 0 and logical % LINE_WORDS == 0:
                            read(meta + MAX_QUERY * U32.size + logical * U32.size, 64)
                        if physical >= shape.pool:
                            break
                        count = min(TILE, visible - first)
                        start = shape.cache_offset(shape.kv_head(head), physical, within)
                        read(k + start, count * HEAD_BYTES)
                        read(v + start, count * HEAD_BYTES)
                        if any(not finite(blob, start + index * HEAD_BYTES)
                               for blob in inputs[1:3] for index in range(count)):
                            break
        events.append(("s_lm2gm", y + offset, HEAD_BYTES))
    return events


def replay(code, shape, inputs, bases=BASES):
    validate_addresses(shape, bases)
    transfer = Transfers(inputs, bases, shape.spans[-1])
    dma, total = 0, 0
    for cluster in range(4):
        for lane in range(16):
            events, steps = walk(code, shape.scalars, bases, cluster, lane, transfer)
            require(events == expected(shape, inputs, bases, lane * 4 + cluster),
                    f"unexpected paged DMA schedule for cluster {cluster} core {lane}")
            dma += len(events)
            total += steps
    require(len(transfer.writers) == shape.queries * SLOTS, "paged attention output coverage")
    return bytes(transfer.output), {"dma_events": dma, "steps": total}


def reject_invalid(code):
    shape = Shape(1, 1, 1, 17, 2, 1)
    baseline = shape.scalars
    inputs = make_fixture(shape, (17,))
    invalid = (
        (1, 33), (2, 4), (3, 16385), (4, 1), (4, 2049), (5, 2),
        (0, 0), (1, 0), (2, 0), (3, 0),
    )
    cases = [(baseline[:index] + (bad,) + baseline[index + 1:], BASES, 4, 16) for index, bad in invalid]
    cases += [
        (baseline, (BASES[0] + 4, *BASES[1:]), 4, 16),
        (baseline, (*BASES[:1], 0x2ffffffc0, *BASES[2:]), 4, 16),
        (baseline, (*BASES[:-1], 0x10000000100), 4, 16),
        (baseline, BASES, 1, 16),
        (baseline, BASES, 4, 8),
    ]
    for fields, bases, clusters, cores in cases:
        transfer = Transfers(inputs, bases, shape.spans[-1])
        events, _ = walk(code, fields, bases, 0, 0, transfer, clusters=clusters, cores=cores)
        require(not events, f"invalid paged launch transferred data: {fields}")
    return len(cases)


def check(code, shape, lengths, variant):
    inputs = make_fixture(shape, lengths, variant)
    output, stats = replay(code, shape, inputs)
    report = compare(shape, lengths, oracle(shape, inputs), output)
    return output, dict(**stats, **report, output_sha256=sha256(output).hexdigest())


def verify(build, *, max_context=False):
    _, code, identity = linked(build)
    cases = [
        ((4, 4, 2, 273, 23), (0, 256, 257, 273), "normal"),
        ((4, 4, 2, 37, 6), (0, 16, 17, 37), "poison"),
        ((4, 2, 1, 19, 3), (0, 16, 18, 19), "stress"),
        ((3, 1, 1, 33, 5), (0, 32, 33), "bad-page"),
        ((17, 1, 1, 1, 2), (0,) * 16 + (1,), "bad-length"),
    ]
    if max_context:
        cases.extend((((1, 1, 1, 4096, 260), (4096,), "normal"),
                      ((1, 1, 1, 16384, 1029), (16384,), "normal")))
    tested = []
    for fields, lengths, variant in cases:
        observed, results = [], []
        for paged in ((1,) if variant == "bad-page" else (0, 1)):
            shape = Shape(*fields, paged)
            output, result = check(code, shape, lengths, variant)
            observed.append(output)
            results.append(dict(shape=shape.scalars, lengths=lengths, **result))
        if len(observed) == 2:
            require(observed[0] == observed[1], "paged replay differed from contiguous replay")
        tested.append(dict(variant=variant, paired=len(observed) == 2, results=results))
    return dict(image_sha256=identity.image_sha256, image_bytes=identity.image_bytes,
                decoded_words=identity.decoded_words, lm_frame=FRAME, rejected=reject_invalid(code), cases=tested)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--max-context", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.build, max_context=args.max_context), indent=2))


if __name__ == "__main__":
    main()
