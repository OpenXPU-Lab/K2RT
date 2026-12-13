# SPDX-License-Identifier: Apache-2.0
"""Check the linked four-token pack and product from two independent builds."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from struct import pack
from types import SimpleNamespace

from tensor import kl1_rows12
from tensor.kl1_flow9.proof import LANE_DELAY, MAC_MASK, MAC_OPCODE, MASK, ONE, SELECTOR_MASK
from tensor.kl1_flow9.proof import dma_read, dma_span, ds_config
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_rows12.proof import DMA, Memory, walk as walk_cl
from tensor.kl1_stream16.proof import BASES, BRANCHES, CL_KNOWN, PRODUCT_KNOWN, digest, run_product

from . import contract


SOURCES = {
    "pack": ("packed_four.xpu", "ef0d98a44ab4b0e869c6f85559231948428dc23141cc81ccd2d6e6664de98bbc", 4352),
    "product": ("product_four.xpu", "aceaaa0f7f061d68328515ca84fcf8ef3174c56efa5d8a05d4f7916435c793bf", 1856),
}
PACK_HEADER_PIN = "a899493d0cc14b04b38a2f41eb0f55f28b56b6d107003512006bedfa028c864d"
SMOKE = (4, 128, 64, 256)
MODEL = ((4, 512, 64, 512), (4, 2048, 64, 2048), (4, 3840, 64, 3840),
         (4, 4096, 64, 4096), (4, 6144, 64, 6144), (4, 2048, 192, 2176))
HOLDOUT = (4, 2432, 128, 2688)


def load_image(side, name):
    """Decode one side for diagnosis. Admission requires both sides below."""
    source, source_pin, frame = SOURCES[name]
    require(digest(Path(__file__).with_name(source).read_bytes()) == source_pin, "four-token source identity")
    if name == "pack":
        require(any((Path(path) / "common.h").is_file()
                    and digest((Path(path) / "common.h").read_bytes()) == PACK_HEADER_PIN
                    for path in kl1_rows12.__path__), "four-token CL header identity")
    artifacts = {ext: (side / f"{name}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm")}
    prefix = f"/out/{side.name}/{name}.elf:".encode()
    require(artifacts["asm"].count(prefix) == 1, "four-token disassembler banner")
    artifacts["asm"] = artifacts["asm"].replace(prefix, f"/out/a/{name}.elf:".encode())
    require(digest(artifacts["bin"]) == contract.IMAGE_PINS[name], "four-token linked image identity")
    code, frame = decode_program(artifacts, name, frame)
    return artifacts, code, frame


def decode_program(artifacts, name, frame):
    raw, listing = artifacts["bin"], artifacts["asm"].decode("ascii")
    admit_linked(artifacts["elf"], listing, image=raw, engine="cl" if name == "pack" else "sdnn")
    code = {}
    for pc, instruction in decode(raw, listing, section="KERNEL").items():
        op = instruction["op"]
        word = int.from_bytes(bytes.fromhex(instruction["bytes"]), "little")
        operands = instruction["operands"].partition("<")[0].strip()
        args = tuple(arg.strip() for arg in operands.split(",")) if operands else ()
        known = CL_KNOWN if name == "pack" else PRODUCT_KNOWN
        require(op in known and DMA.get(word & 0xfc000000) == (op if op in DMA.values() else None),
                f"four-token unexpected {name} instruction {pc:#x} {op}")
        if name == "product":
            require(MAC_OPCODE.get(word & MAC_MASK) == (op if op in MAC_OPCODE.values() else None),
                    "four-token SDNN machine class differs from listing")
        if op in ("mm", "mm_cfg"):
            selector = (word & SELECTOR_MASK) >> 6
            require(selector == int(args[-1], 0) and selector in ((16,) if op == "mm" else (0, 1, 2)),
                    "four-token W8 MAC selector")
        if op == "mfence":
            require(word == 0xfc000002, "four-token metadata/pack DMA fence encoding")
        if op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006, "four-token aperture encoding")
        code[pc] = op, args
    if frame is None:
        op, args = code[12]
        require(op == "addi" and args[:2] == ("sp", "sp"), "four-token scalar stack setup")
        frame = -int(args[2], 0)
        require(0 < frame <= 2048 and frame % 64 == 0, "four-token scalar stack extent")
    require(code[12] == ("addi", ("sp", "sp", str(-frame))), "four-token scalar stack frame")
    for pc, (op, args) in code.items():
        if op in BRANCHES or op == "j":
            target = pc + int(args[-1], 0)
            require(target >= 4 and target in code, "four-token branch leaves KERNEL")
    return code, frame


def prove_pack(code, frame, groups):
    tokens = contract.TOKENS
    spans = contract.pack_spans((tokens, groups))
    values = tuple((((i * 37) % 257 - 128) / 256) * 2.0 ** ((i // 1024) % 12 - 6)
                   for i in range(spans[0] // 4))
    raw = pack(f"<{len(values)}f", *values)
    bases = BASES[:3]
    invalid = bytearray(raw)
    for token, value in ((1, float("inf")), (3, float("nan"))):
        offset = ((token + 1) * groups * 32 - 1024) * 4
        invalid[offset:offset + 4] = pack("<f", value)
    for payload in (raw, bytes(invalid)):
        memory = Memory(SimpleNamespace(spans=spans), bases, (payload,))
        reads = []
        for cluster in range(4):
            for lane in range(16):
                moves = walk_cl(code, frame, (tokens, groups), bases, cluster, lane, memory)
                reads.extend((address, size) for op, address, size in moves if op == "l_gm2lm")
        expected = contract.packed_reference(payload, tokens, groups)
        require(len(memory.written) * 4 == sum(map(len, expected))
                and tuple(map(bytes, memory.outputs.values())) == expected, "four-token CL activation or fail-zero bytes")
        require(sorted(reads) == [(bases[0] + i * 4096, 4096) for i in range(spans[0] // 4096)],
                "four-token CL must read each token slice once")


def ew_events(chunk, last, product, scales, out, exponents, valid, *, compact=False):
    tokens, rows = 4, 16
    temp, digits, acc, piece = ((71680, 73728, 75776, 76288) if compact else (163840, 196608, 198656, 199168))
    for value, selector in ((0, 10), (0, 0), (16, 1)):
        yield 3, "ew_cfg", (value, 0, 0, selector)
    second = chunk % 2 == 1
    if compact:
        for group in range(16):
            start = not second and group == 0
            destination = digits if start else temp
            yield 3, "ew_cfg", (rows, 0, 0, 2)
            for half in range(2):
                yield 3, "ewcoeff_cfg", (0, scales + group * 128 + half * 64, ONE, 2)
                yield 3, "dsmul", (destination + half * rows * 64,
                                    product + (group * 2 + half) * rows * 64, 76800, 1)
            if not start:
                yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
                yield 3, "ew_cfg", (2 * rows, 0, 0, 2)
                yield 3, "dsmadd", (digits, digits, temp, 1)
    else:
        yield 3, "ewcoeff_cfg", (0, 0, ONE, 0)
        yield 3, "ew_cfg", (128, 0, 0, 2)
        if not second:
            yield 3, "ew_cfg", (2 * rows, 0, 0, 2)
            yield 3, "dsmul", (digits, product, scales, 1)
            yield 3, "ew_cfg", (128, 0, 0, 2)
        for offset in range(0, 32768, 8192):
            yield 3, "dsmul", (temp + offset, product + offset, scales + offset, 1)
        yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
        yield 3, "ew_cfg", (2 * rows, 0, 0, 2)
        for group in range(0 if second else 1, 16):
            yield 3, "dsmadd", (digits, digits, temp + group * 128 * rows, 1)
    if not second:
        return
    stripe = chunk // 2
    dst = acc if stripe == 0 else piece
    yield 3, "ew_cfg", (1, 0, 0, 2)
    for token in range(tokens):
        exponent = exponents[token][stripe] + 127
        hi, lo, fine = (exponent << 23, (exponent - 7) << 23, (exponent - 14) << 23) if valid[token] else (0, 0, 0)
        yield 3, "ewcoeff_cfg", (hi, lo, 0, 0)
        start = digits + token * 256
        first, second_half = dst + token * 64, dst + (tokens + token) * 64
        yield 3, "dsmadd", (first, start, start + 64, 1)
        yield 3, "dsmadd", (second_half, start + rows * 64, start + (rows + 1) * 64, 1)
        yield 3, "ewcoeff_cfg", (ONE, fine, 0, 0)
        yield 3, "dsmadd", (first, first, start + 128, 1)
        yield 3, "dsmadd", (second_half, second_half, start + (rows + 2) * 64, 1)
    yield 3, "ew_cfg", (2 * tokens, 0, 0, 2)
    if stripe:
        yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
        yield 3, "dsmadd", (acc, acc, piece, 1)
    if last:
        yield 3, "ewcoeff_cfg", (ONE, 0, 0, 0)
        yield 3, "dsmadd", (out, acc, acc, 0)


def expected_events(shape, bases, cluster, lane, exponents, valid, *, compact=False):
    tokens, n, groups, pitch = shape
    x, w, scale_ptr, meta, y = bases
    rows = 16
    chunks = groups // 16
    units = n // 128 * chunks
    if lane == 0:
        for first in range(0, groups, 64):
            count = min(groups - first, 64)
            yield from dma_read(5, x + first * rows * 32, ((count - 1) * rows + 32) * 32, 0, 64, 64)
            yield from ds_config(0, 32, 0)
            for group in range(count):
                src, dst = rows * 32 * group, 1024 * (first + group)
                yield 0, "shuffle_batch", (32, src, dst, 1)
                yield 0, "shuffle_batch", (32, src + 512, dst + 1, 1)
            if compact and first + count == groups:
                yield from ds_config(0, 32, 2)
                for row in range(16):
                    yield 0, "shuffle_coa", (1, count * 512 + (row % 8) * 64, 76800 + row * 64, 4)
    elif lane == 5:
        yield "meta", meta, tokens * (groups // 32) * 64
    for step in range(units + 5):
        yield "sync", ()
        unit = step - LANE_DELAY[lane]
        if not 0 <= unit < units:
            continue
        tile, chunk = divmod(unit, chunks)
        col = 128 * tile + 32 * cluster
        slot, last = unit % 2, chunk == chunks - 1
        weights, product, scale_dma = slot * 32768, slot * 32768, slot * 8192
        scales, out = 65536 + unit % 3 * (2048 if compact else 32768), slot * 4096
        weight_offset = col * groups + chunk * 512
        if lane == 0:
            yield from dma_read(5, w + weight_offset * 32, 16384, weights, 64, 64)
        elif lane == 1:
            yield from dma_read(6, scale_ptr + weight_offset * 2, 1024, scale_dma, 256, 16)
        elif lane == 2:
            yield from ds_config(0, 32, 0)
            yield 0, "shuffle_coa", (512, weights, weights, 2)
            yield 0, "shuffle_coa", (512, weights + 16, weights + 1, 2)
        elif lane == 3:
            yield from ds_config(1, 32, 2)
            for group in range(16):
                src = scale_dma + group * 128
                if compact:
                    dst = scales + group * 128
                    yield 1, "shuffle_coa", (1, src, dst, 4)
                    yield 1, "shuffle_coa", (1, src + 64, dst + 64, 4)
                else:
                    dst = scales + group * 128 * rows
                    for row in range(rows):
                        yield 1, "shuffle_coa", (1, src, dst + row * 64, 4)
                        yield 1, "shuffle_coa", (1, src + 64, dst + (row + rows) * 64, 4)
        elif lane == 4:
            for args in ((0, 1, 0, 2), (0, ONE, 0, 1), (rows, 32, rows, 0)):
                yield 2, "mm_cfg", args
            for group in range(16):
                yield 2, "mm", (product + group * 128 * rows, (chunk * 16 + group) * 1024,
                                weights + group * 1024, 16)
        elif lane == 5:
            yield from ew_events(chunk, last, product, scales, out, exponents, valid, compact=compact)
        elif lane == 6 and last:
            yield 4, "rs_cfg", (0, 1, 2, 1)
            yield 4, "rs_cfg", (0, tokens, 0, 3)
            yield 4, "rs_row", (16, out, out, 16)
            yield 4, "rs_row", (16, out + tokens * 64, out + 64, 16)
        elif lane == 7 and last:
            address = y + col * 4
            dma_span(address, (tokens - 1) * pitch * 4 + 128)
            yield 7, "l2_mov_cfg", (address >> 32, 256, 0, 0)
            yield 7, "l2_mov_2d_cfg", (pitch * 4, 128, tokens, 0)
            yield 7, "l2_mov", (address & MASK, out, 128, 4)
    yield "sync", ()


def prove_product(code, frame, shape, invalid_token=None, *, compact=False):
    tokens, n, groups, _ = shape
    for ptr, size in zip(BASES, contract.product_spans(shape), strict=True):
        dma_span(ptr, size)
    slices = groups // 32
    exponents = [tuple((3 * t + 5 * s) % 17 - 9 for s in range(slices)) for t in range(tokens)]
    status = tuple(word for t, row in enumerate(exponents) for s, exponent in enumerate(row)
                   for word in (exponent & MASK, int(t == invalid_token and s == slices - 1), *(0,) * 14))
    valid = [t != invalid_token for t in range(tokens)]
    counts = Counter()
    for cluster in range(4):
        for lane in range(8):
            observed = run_product(code, frame, shape, BASES, cluster, lane, status)
            expected = expected_events(shape, BASES, cluster, lane, exponents, valid, compact=compact)
            for i, (actual, target) in enumerate(zip(observed, expected, strict=True)):
                if actual != target:
                    raise ValueError(f"four-token {shape} cluster {cluster} lane {lane} event {i}: {actual} != {target}")
                counts[actual[1] if isinstance(actual[0], int) else actual[0]] += 1
    require(counts["mm"] == n * groups // 32 and counts["l2_mov_2d_cfg"] == n // 32,
            "four-token MAC tile and output counts")
    return dict(counts)


def prove_storage(shape, *, compact=False):
    tokens, n, groups, pitch = shape
    x, w, scales, meta, y = contract.product_spans(shape)
    # Maximum byte address touched in each logical SRAM space, including
    # padding, double buffering and the N32 output arrangement.
    spaces = {
        "L1D": (groups * 1024, 192 << 10),
        "L1W": (32768 + 16384, 64 << 10),
        "L1E": (77824 if compact else 199168 + 2 * tokens * 64, 256 << 10),
        "L2_0": (max((min(groups, 64) + 1) * 512, 32768 + 16384), 64 << 10),
        "L2_1": (8192 + 2048, 16 << 10),
        "L2E": (4096 + tokens * 128, 8 << 10),
        "L2R": (4096 + tokens * 128, 8 << 10),
    }
    for name, (used, limit) in spaces.items():
        require(used <= limit, f"four-token {name} extent")

    l1e = ((0, 65536), (65536, 163840), (163840, 196608),
           (196608, 198656), (198656, 199168), (199168, 199680))
    extent = (2 * 32768, 3 * 32768, 32768, 2 * 16 * 64, 2 * tokens * 64, 2 * tokens * 64)
    if compact:
        l1e = ((0, 65536), (65536, 71680), (71680, 73728), (73728, 75776),
               (75776, 76288), (76288, 76800), (76800, 77824))
        extent = (2 * 32768, 3 * 2048, 2048, 2048, 512, 512, 1024)
        require(((groups - 1) % 64 + 1) * 512 + 512 <= spaces["L2_0"][0], "four-token zero tail DMA extent")
    require(all(end - start == size for (start, end), size in zip(l1e, extent, strict=True))
            and all(left[1] <= right[0] for left, right in zip(l1e, l1e[1:])), "four-token overlapping L1E regions")

    chunks = groups // 16
    units = n // 128 * chunks
    # Unit indices are local pipeline clocks for ownership. A strictly later
    # phase starts only after every role's completion fence and the barrier.
    live_ranges = {
        "weight_dma": (0, 1, 2), "scale_dma": (0, 1, 2),
        "L1W": (1, 2, 2), "product_L1E": (2, 3, 2), "scale_L1E": (1, 3, 3),
        "output_L2E": (3, 4, 2), "output_L2R": (4, 5, 2),
    }
    require(all(first + stride > last for first, last, stride in live_ranges.values()),
            "four-token round-robin storage reused before consumption")
    require(chunks >= 2 and chunks % 2 == 0 and units >= chunks,
            "four-token EW digit accumulator must stay live across paired chunks")

    # Verify the final span of each monotonic GM traversal. All intermediate
    # work items use exactly one 16-group, 32-column rectangle.
    final_weight = ((n - 32) * groups + (chunks - 1) * 512) * 32 + 16384
    final_scale = ((n - 32) * groups + (chunks - 1) * 512) * 2 + 1024
    final_load = ((groups - 1) * 16 + 32) * 32
    final_output = (tokens - 1) * pitch * 4 + (n - 32) * 4 + 128
    require((final_load, final_weight, final_scale, tokens * (groups // 32) * 64, final_output)
            == (x, w, scales, meta, y), "four-token live GM traversal exceeds operand spans")
    return {name: used for name, (used, _) in spaces.items()}


def verify_rejections(pack_code, pack_frame, product_code, product_frame):
    shape = SMOKE
    spans = contract.pack_spans((shape[0], shape[2]))
    pack_cases = [((2, 64), BASES[:3], 4, 16), ((4, 63), BASES[:3], 4, 16),
                  ((4, 224), BASES[:3], 4, 16), ((4, 64), BASES[:3], 3, 16),
                  ((4, 64), BASES[:3], 4, 8)]
    product_cases = [(s, BASES, 4, 8) for s in ((2, 128, 64, 256), (4, 129, 64, 256),
                                               (4, 128, 33, 256), (4, 256, 64, 128),
                                               (4, 6272, 64, 6272), (4, 128, 224, 256),
                                               (4, 128, 64, 65664))]
    product_cases.extend(((shape, BASES, 3, 8), (shape, BASES, 4, 7)))
    for bad in (0, 0x1000000000, 0x1ffffffc0, 0x100000041):
        for pointer in range(3):
            bases = (*BASES[:pointer], bad, *BASES[pointer + 1:3])
            pack_cases.append(((4, 64), bases, 4, 16))
        for pointer in range(5):
            bases = (*BASES[:pointer], bad, *BASES[pointer + 1:])
            product_cases.append((shape, bases, 4, 8))
    for scalars, bases, clusters, cores in pack_cases:
        memory = Memory(SimpleNamespace(spans=spans), bases, (bytes(spans[0]),))
        for cluster in range(clusters):
            for lane in range(cores):
                require(not walk_cl(pack_code, pack_frame, scalars, bases, cluster, lane, memory,
                                    cores=cores, clusters=clusters), "four-token pack rejected launch issued DMA")
    for scalars, bases, clusters, cores in product_cases:
        for cluster in range(clusters):
            for lane in range(cores):
                require(not run_product(product_code, product_frame, scalars, bases, cluster, lane, (),
                                        cores=cores, clusters=clusters), "four-token product rejected launch issued work")
    return len(pack_cases) + len(product_cases)


def admit(directory, shapes):
    require(not (directory / "a").samefile(directory / "b"), "four-token needs two independent builds")
    linked = {}
    for name in SOURCES:
        left, code, frame = load_image(directory / "a", name)
        right, _, _ = load_image(directory / "b", name)
        require(left == right, f"four-token {name} independent build mismatch")
        linked[name] = (left, code, frame)
    _, pack_code, pack_frame = linked["pack"]
    _, product_code, product_frame = linked["product"]
    for groups in sorted({shape[2] for shape in shapes}):
        prove_pack(pack_code, pack_frame, groups)
    cases = [dict(shape=shape, storage_high_water_bytes=prove_storage(shape),
                  instructions=prove_product(product_code, product_frame, shape)) for shape in shapes]
    invalid = prove_product(product_code, product_frame, SMOKE, invalid_token=3)
    negative = verify_rejections(pack_code, pack_frame, product_code, product_frame)
    return dict(images={name: {ext: digest(blob) for ext, blob in payload.items()}
                        for name, (payload, _, _) in linked.items()},
                cases=cases, rejected_configurations=negative, invalid_token_trace=invalid)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--shape", type=int, nargs=4, action="append", metavar=("M", "N", "GROUPS", "PITCH"))
    args = cli.parse_args()
    print(json.dumps(admit(args.directory, args.shape or (SMOKE, *MODEL, HOLDOUT)), indent=2))


if __name__ == "__main__":
    main()
