# SPDX-License-Identifier: Apache-2.0
"""Admit both linked CL images and replay real instruction and DMA paths."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from math import copysign, inf
from operator import mul, xor
from pathlib import Path
from struct import pack_into, unpack_from

from tensor.kl1_attention12.proof import FLOAT, INTEGER, KNOWN, MEMORY
from tensor.kl1_flow9.proof import BRANCH, MASK, STACK_TOP, normalize_listing
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_paged13.contract import F32, HEAD_BYTES, IMAGE_SHA256, LINE_WORDS, MAX_QUERY, PAGE, SLOTS, TILE, U32
from tensor.kl1_paged13.contract import fingerprint, input_metadata, validate_addresses

from .contract import CASES, STATE, compare_full, fixture, inspect_scratch, page_range, scratch_span, splits_for


BASES = (0x101000040, 0x202000080, 0x3030000c0, 0x404000100, 0x505000140, 0x606000180)
IMAGES = ("split", "merge")
SMOKE = ("smoke", "poison", "bad-page", "bad-length", "stress")


def digest(data):
    return sha256(data).hexdigest()


def source_digest():
    return digest(Path(__file__).with_name("split.xpu").read_bytes())


@dataclass(frozen=True)
class Linked:
    code: dict
    entry: int
    frame: int
    hashes: dict


def instructions(rows, entry, frame, size):
    code = {}
    for pc, row in rows.items():
        op = row["op"]
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(op in KNOWN or op in ("muli", "xor", "xori", "jal", "jr"), f"unreviewed CL op {op} at {pc:#x}")
        dma = {0x74000000: "l_gm2lm", 0x78000000: "s_lm2gm"}
        require(dma.get(word & 0xfc000000) == (op if op in MEMORY else None), f"raw CL DMA at {pc:#x}")
        operands = row["operands"].partition("<")[0].strip()
        args = tuple(part.strip() for part in operands.split(",")) if operands else ()
        if op in FLOAT:
            require(word & 0xfc0007ff == (0x04000000 | FLOAT[op][0]), f"raw FP32 op at {pc:#x}")
        if op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006, f"raw DMA aperture op at {pc:#x}")
        if op == "mfence":
            require(word == 0xfc000002, f"raw DMA fence at {pc:#x}")
        if op == "muli":
            require(word & 0xfc000000 == 0x18000000, f"raw multiply immediate at {pc:#x}")
        if op == "xor":
            require(word & 0xfc0007ff == 7, f"raw integer XOR at {pc:#x}")
        if op == "xori":
            require(word & 0xfc000000 == 0x2c000000, f"raw integer immediate XOR at {pc:#x}")
        if op == "jal":
            require(word & 0xfc000000 == 0xf8000000 and int(args[0], 0) == word & 0x03ffffff,
                    f"raw absolute call at {pc:#x}")
        if op == "jr":
            require(word == 0xf7e00000 and args == ("r31",), "only the linked helper may return indirectly")
        code[pc] = op, args
    require(code[0] == ("j", (str(entry),)) and code[entry + 8] == ("addi", ("sp", "sp", str(-frame))),
            "CL entry or stack frame")
    calls = [(pc, int(args[0], 0)) for pc, (op, args) in code.items() if op == "jal"]
    require(len(calls) <= 1, "unexpected linked helper call structure")
    helper = calls[0][1] if calls else size
    if calls:
        require(entry < calls[0][0] < helper < size and helper in code and code[size - 4] == ("jr", ("r31",))
                and all(op in INTEGER or op in ("sw_lm", "jr") for pc, (op, _) in code.items() if pc >= helper),
                "linked arithmetic helper may use scalar math and LM stores only")
    for pc, (op, args) in code.items():
        if pc >= entry and op in (*BRANCH, "j"):
            require(entry <= pc + int(args[-1], 0) < helper, f"branch escapes the kernel at {pc:#x}")
        if op == "jr":
            require(pc == size - 4 and pc >= helper, "indirect exit outside arithmetic helper")
    return code


def linked(build, stem):
    a, b = build / "a", build / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "need two distinct linked build directories")
    files = []
    for directory in (a, b):
        item = {ext: (directory / f"{stem}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm", "sections")}
        banner = f"/{directory.name}/{stem}.elf:\tfile format ELF32-xpu".encode("ascii")
        for ext in ("asm", "sections"):
            item[ext] = normalize_listing(item[ext].replace(banner, b"/block.elf:\tfile format ELF32-xpu", 1))
        files.append(item)
    require(files[0] == files[1], f"{stem} independent build bytes differ")
    payload = files[0]
    image, assembly = payload["bin"], payload["asm"].decode("ascii")
    identity = admit_linked(payload["elf"], assembly, image=image, engine="cl")
    rows = decode(image, assembly, section="KERNEL")
    entry = int(rows[0]["operands"].partition("<")[0].strip(), 0)
    frame_row = rows[entry + 8]
    frame = -int(frame_row["operands"].split(",")[-1], 0)
    require(0 < frame <= 16384 and frame % 64 == 0, f"{stem} unadmitted stack frame")
    code = instructions(rows, entry, frame, len(image))
    return Linked(code, entry, frame,
                  {**{name: digest(data) for name, data in payload.items()}, "words": identity.decoded_words,
                   "entry": entry, "stack_bytes": frame, "image_bytes": len(image)})


class Memory:
    def __init__(self, inputs, bases, output_span, store_span):
        self.inputs = dict(zip(bases[:-1], inputs, strict=True))
        self.target = bases[-1]
        self.output = bytearray(b"\xA5" * output_span)
        self.store_span = store_span
        self.writers = set()

    def read(self, address, size):
        for base, data in self.inputs.items():
            offset = address - base
            if 0 <= offset <= len(data) - size:
                return unpack_from(f"<{size // U32.size}I", data, offset)
        raise ValueError(f"read outside admitted GM at {address:#x}/{size}")

    def write(self, address, values):
        offset = address - self.target
        require(0 <= offset <= len(self.output) - self.store_span and offset % self.store_span == 0
                and offset not in self.writers and len(values) * U32.size == self.store_span,
                f"unadmitted or overlapping GM write at {address:#x}")
        self.writers.add(offset)
        pack_into(f"<{len(values)}I", self.output, offset, *values)


def walk(image, fields, bases, cluster, lane, memory, *, clusters=4, cores=16):
    params = (cluster, clusters, cores, *(word for base in bases for word in (base & MASK, base >> 32)), *fields)
    source, registers, local, events = image.code, {"zero": 0}, {}, []
    pc, high, pending, return_pc = 0, None, None, None
    lm_start = STACK_TOP - image.frame

    def value(argument):
        return registers[argument] if argument[0].isalpha() else int(argument, 0)

    def put(register, word):
        if register != "zero":
            registers[register] = word & MASK

    def address(argument):
        offset, register = argument.removesuffix(")").split("(")
        return (int(offset, 0) + value(register)) & MASK

    def lm_address(argument):
        location = address(argument)
        require(lm_start <= location < STACK_TOP and location % U32.size == 0, "scalar LM address extent")
        require(pending is None or not pending[0] <= location < pending[1], "unfenced scalar LM access")
        return location

    for steps in range(45_000_000):
        require(pc in source and (pc == 0 or pc >= image.entry), "branch outside linked entry")
        opcode, arguments = source[pc]
        following = pc + 4
        if opcode == "ret":
            require(pending is None and return_pc is None and registers.get("sp") == STACK_TOP, "unretired return")
            return events, steps + 1
        if opcode in BRANCH:
            if BRANCH[opcode](value(arguments[0]), value(arguments[1])):
                following = pc + value(arguments[2])
        elif opcode == "j":
            following = pc + value(arguments[0])
        elif opcode == "jal":
            require(pending is None and return_pc is None, "nested or unfenced helper call")
            return_pc = following
            put("r31", return_pc)
            following = value(arguments[0])
        elif opcode == "jr":
            require(return_pc is not None and value(arguments[0]) == return_pc, "helper return address")
            following, return_pc = return_pc, None
        elif opcode == "load_param":
            offset = value(arguments[1])
            require(0 <= offset < len(params), "parameter read extent")
            put(arguments[0], params[offset])
        elif opcode == "core_id":
            put(arguments[0], lane)
        elif opcode == "lw_lm":
            put(arguments[0], local[lm_address(arguments[1])])
        elif opcode == "sw_lm":
            local[lm_address(arguments[1])] = value(arguments[0])
        elif opcode == "cfg_haddr":
            require(pending is None, "DMA aperture changed before fence")
            high = value(arguments[0])
        elif opcode in MEMORY:
            size, scratch, low = value(arguments[0]), value(arguments[1]), address(arguments[2])
            require(pending is None and high is not None and 0 <= high < 16 and size > 0
                    and size % 64 == scratch % 64 == low % 64 == 0 and low + size <= 1 << 32
                    and lm_start <= scratch < scratch + size <= STACK_TOP, f"DMA address or fence at {pc:#x}")
            gm = (high << 32) | low
            if opcode == "l_gm2lm":
                for word, datum in enumerate(memory.read(gm, size)):
                    local[scratch + word * U32.size] = datum
            else:
                memory.write(gm, tuple(local[scratch + i] for i in range(0, size, U32.size)))
            pending = (scratch, scratch + size)
            events.append((opcode, gm, size))
        elif opcode == "mfence":
            require(pending is not None, "empty fence")
            pending = None
        elif opcode == "rset":
            require(pc == image.entry and arguments == ("zero",), "register reset outside entry")
        elif opcode in FLOAT:
            left, right = (F32.unpack(U32.pack(value(arg)))[0] for arg in arguments[1:])
            result = FLOAT[opcode][1](left, right)
            if type(result) is not bool:
                try:
                    result = U32.unpack(F32.pack(result))[0]
                except OverflowError:
                    result = U32.unpack(F32.pack(copysign(inf, result)))[0]
            put(arguments[0], result)
        elif opcode == "andi" and arguments[0] == "zero" and arguments[2] == "0":
            pass
        else:
            operation = mul if opcode == "muli" else xor if opcode in ("xor", "xori") else INTEGER[opcode]
            put(arguments[0], operation(value(arguments[1]), value(arguments[2])))
        pc = following
    raise ValueError("worker exceeded the instruction replay bound")


def split_schedule(shape, inputs, shift, bases, worker, *, head_bytes=HEAD_BYTES, tile=TILE, state_bytes=STATE.size):
    lengths, pages = input_metadata(shape, inputs)
    splits = splits_for(shift)
    q, k, v, meta, scratch = bases
    for job in range(worker, shape.queries * SLOTS * splits, 64):
        head_job, split = divmod(job, splits)
        row, head = divmod(head_job, SLOTS)
        visible = lengths[row]
        if head < shape.heads:
            yield "l_gm2lm", meta + (row // LINE_WORDS) * 64, 64
            if 0 < visible <= shape.context and (logical := page_range(visible, split, splits)):
                offset = head_job * head_bytes
                yield "l_gm2lm", q + offset, head_bytes
                if _finite(inputs[0], offset, head_bytes):
                    for page in logical:
                        physical = pages[page]
                        if shape.paged and (page == logical.start or page % LINE_WORDS == 0):
                            yield "l_gm2lm", meta + MAX_QUERY * U32.size + page // LINE_WORDS * 64, 64
                        if physical >= shape.pool:
                            break
                        end = min(PAGE, visible - page * PAGE)
                        poison = False
                        for part in range(0, end, tile):
                            count = min(tile, end - part)
                            cache = shape.cache_offset(shape.kv_head(head), physical, part)
                            yield "l_gm2lm", k + cache, count * head_bytes
                            yield "l_gm2lm", v + cache, count * head_bytes
                            if any(not _finite(body, cache + token * head_bytes, head_bytes)
                                   for body in inputs[1:3] for token in range(count)):
                                poison = True
                                break
                        if poison:
                            break
        yield "s_lm2gm", scratch + job * state_bytes, state_bytes


def _finite(blob, offset, head_bytes=HEAD_BYTES):
    return all(word & 0x7fffffff <= 0x41800000 for word in unpack_from(f"<{head_bytes // 4}I", blob, offset))


def merge_schedule(shape, shift, bases, worker, *, head_bytes=HEAD_BYTES, state_bytes=STATE.size):
    scratch, y = bases
    size = splits_for(shift) * state_bytes
    for job in range(worker, shape.queries * SLOTS, 64):
        if job % SLOTS < shape.heads:
            yield "l_gm2lm", scratch + job * size, size
        yield "s_lm2gm", y + job * head_bytes, head_bytes


def replay(images, case, inputs, shift, bases=BASES):
    shape = case.shape
    validate_addresses(shape, (*bases[:4], bases[-1]))
    scratch_size = scratch_span(shape, shift)
    scratch_base = bases[-2]
    require(scratch_base % 64 == 0 and 0 < scratch_base < scratch_base + scratch_size <= 1 << 36
            and scratch_base >> 32 == (scratch_base + scratch_size - 1) >> 32, "scratch proof aperture")
    split_bases, merge_bases = bases[:5], bases[4:]
    split_fields = (*shape.scalars, shift)
    merge_fields = (shape.queries, shape.heads, shift)
    split = Memory(inputs, split_bases, scratch_size, STATE.size)
    merge = Memory((split.output,), merge_bases, shape.spans[-1], HEAD_BYTES)
    facts = {}
    stages = (("split", split, split_fields, split_bases, split_schedule, (shape, inputs, shift, split_bases)),
              ("merge", merge, merge_fields, merge_bases, merge_schedule, (shape, shift, merge_bases)))
    for stage, memory, fields, addresses, schedule, args in stages:
        steps = transfers = 0
        for lane in range(16):
            for cluster in range(4):
                events, count = walk(images[stage], fields, addresses, cluster, lane, memory)
                require(events == list(schedule(*args, lane * 4 + cluster)), f"{stage} linked DMA schedule")
                steps += count
                transfers += len(events)
        require(len(memory.writers) * memory.store_span == len(memory.output), f"{stage} live write coverage")
        facts[stage] = {"machine_steps": steps, "dma_events": transfers, "writes": len(memory.writers)}
    return bytes(merge.output), bytes(split.output), facts


def reject_invalid(images):
    case, inputs, _ = fixture("smoke")
    shape = case.shape
    facts = {}
    for stage, bases, fields, span, output_width in (
        ("split", BASES[:5], (*shape.scalars, 2), scratch_span(shape, 2), STATE.size),
        ("merge", BASES[4:], (shape.queries, shape.heads, 2), shape.spans[-1], HEAD_BYTES),
    ):
        malformed_fields = [(0, 0), (0, 33), (1, 0), (1, 5), (len(fields) - 1, 5)]
        if stage == "split":
            malformed_fields.extend(((2, 2), (3, 0), (3, 16385), (4, 1), (4, 2049), (5, 2)))
        attempts = [(fields[:i] + (bad,) + fields[i + 1:], bases, 4, 16) for i, bad in malformed_fields]
        attempts.extend(((fields, bases, 1, 16), (fields, bases, 4, 8)))
        for index in range(len(bases)):
            for bad in (0, 0x101000044, 0x2ffffffc0, 0x10000000100):
                attempts.append((fields, bases[:index] + (bad,) + bases[index + 1:], 4, 16))
        for params, pointers, clusters, cores in attempts:
            operands = inputs if stage == "split" else (bytes(scratch_span(shape, 2)),)
            memory = Memory(operands, pointers, span, output_width)
            events, _ = walk(images[stage], params, pointers, 0, 0, memory, clusters=clusters, cores=cores)
            require(not events, f"{stage} malformed launch transferred data: {params}, {pointers}")
        facts[stage] = len(attempts)
    return facts


def verify(build, workloads, shifts, *, network=None, image=0, block=0):
    images = {stage: linked(build, stage) for stage in IMAGES}
    records = []
    for name in workloads:
        case, inputs, reference = fixture(name, network=network, image=image, block=block)
        for shift in shifts:
            output, scratch, facts = replay(images, case, inputs, shift)
            records.append({"case": name, "scalars": case.shape.scalars, "shift": shift,
                            "input_sha256": fingerprint(inputs), "reference_sha256": digest(reference),
                            "output_sha256": digest(output), "scratch_sha256": digest(scratch),
                            "metrics": compare_full(case, reference, output), "stages": facts,
                            "states": inspect_scratch(case, shift, inputs, scratch)})
    return {"schema": 1, "source_sha256": source_digest(), "images": {s: i.hashes for s, i in images.items()},
            "baseline_image_sha256": IMAGE_SHA256, "rejected": reject_invalid(images), "cases": records}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--shift", type=int, choices=range(5), action="append", default=None)
    parser.add_argument("--network", type=Path)
    parser.add_argument("--image", type=int, default=0)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    proof = verify(args.build, args.case or SMOKE, args.shift or (2,), network=args.network,
                   image=args.image, block=args.block)
    encoded = json.dumps(proof, indent=2) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(encoded)
        print(f"{len(proof['cases'])} linked cases, SHA-256 {digest(encoded.encode('utf-8'))}")


if __name__ == "__main__":
    main()
