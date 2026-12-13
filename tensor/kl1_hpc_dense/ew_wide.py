# SPDX-License-Identifier: Apache-2.0
"""Admission and result signatures for the single-cluster EW coefficient probe."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from struct import pack, unpack

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps
from tensor.kl1_flow9.proof import MASK, ONE, dma_read, ds_config, walk
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_stream16.proof import BASES, BRANCHES, PRODUCT_KNOWN, SCALAR


NAME = "ew_wide"
SCALE = 16384
ZERO = 32768
SOURCE_PIN = "9ee330dca4b0868913534568a88e07f49363699aa9135485d26b2ea65482ed24"
IMAGE_PIN = "b69d2a2a83e203b092625ea812fc4a0778f80c60d8f38e04c7467c64fa057ad7"


def spans(args):
    rows, vector = args
    if type(rows) is not int or type(vector) is not int or rows not in (32, 64, 128) or vector not in (0, 1):
        raise ValueError("wide EW probe requires 32, 64 or 128 rows and one of two coefficient modes")
    return rows * 64, rows * 128, rows * 64


PROBE = Kernel(Signature("hpc_dense_ew_wide", ("f32", "f32", "f32"), ("row16", "row16", "row16")),
               "k2rt_hpc_dense_ew_wide", (BUFFER,) * 3 + (U32,) * 2, 4, 8,
               frozenset({"kl1.sdnn"}), spans)


def lower(pd, input_view, scale_view, output_view, args, capacities):
    views = (input_view, scale_view, output_view)
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]):
        raise ValueError("EW probe operands overlap")
    launch = Launch(pd, PROBE, (*views, *args))
    check_launch(launch, launch.kernel, capacities)
    return launch


def catalog(directory):
    image = (directory / f"{NAME}.bin").read_bytes()
    if digest(image) != IMAGE_PIN:
        raise ValueError("unexpected EW probe image")
    return {PROBE.symbol: (dict(pc=0, sha256=IMAGE_PIN, payload_bytes=len(image)), image)}


def digest(raw):
    return sha256(raw).hexdigest()


def fixture(rows):
    spans((rows, 0))
    data = [(index + 1) * (-1 if index % 2 else 1) / 16 for index in range(rows * 16)]
    scales = [(index + 3) / 32 for index in range(rows * 16)]
    return pack(f"<{rows * 16}f", *data), pack(f"<{rows * 16}f", *scales) + bytes(rows * 64)


def reference(input_raw, scale_raw, rows):
    if (len(input_raw), len(scale_raw)) != spans((rows, 0))[:2]:
        raise ValueError("EW probe reference extent")
    if scale_raw[rows * 64:] != bytes(rows * 64):
        raise ValueError("EW probe requires a positive-zero operand tail")
    words = rows * 16
    data, scales = unpack(f"<{words}f", input_raw), unpack(f"<{words}f", scale_raw[:rows * 64])
    return {
        "broadcast": pack(f"<{words}f", *(x * scales[i % 16] for i, x in enumerate(data))),
        "rowwise": pack(f"<{words}f", *(x * scale for x, scale in zip(data, scales, strict=True))),
    }


def timeline(rows, coefficient, pointers):
    input_base, scale_base, output_base = pointers
    size = rows * 64
    yield from dma_read(5, input_base, size, 0, 0, 0)
    yield from dma_read(5, scale_base, 2 * size, SCALE, 0, 0)
    yield from ds_config(0, 32, 2)
    for row in range(rows):
        offset = row * 64
        yield 0, "shuffle_coa", (1, offset, offset, 4)
        yield 0, "shuffle_coa", (1, SCALE + (offset if coefficient else 0), SCALE + offset, 4)
        if coefficient:
            yield 0, "shuffle_coa", (1, SCALE + size + offset, ZERO + offset, 4)
    for value, selector in ((0, 10), (0, 0), (16, 1), (rows, 2)):
        yield 3, "ew_cfg", (value, 0, 0, selector)
    if coefficient:
        yield 3, "ewcoeff_cfg", (0, SCALE, ONE, 2)
        yield 3, "dsmul", (0, 0, ZERO, 0)
    else:
        yield 3, "ewcoeff_cfg", (0, 0, ONE, 0)
        yield 3, "dsmul", (0, 0, SCALE, 0)
    yield 4, "rs_cfg", (0, 1, 1, 1)
    yield 4, "rs_cfg", (0, rows, 0, 3)
    yield 4, "rs_row", (16, 0, 0, 16)
    yield 7, "l2_mov_cfg", (output_base >> 32, 256, 0, 0)
    yield 7, "l2_mov", (output_base & MASK, 0, size, 0)


def load(directory):
    require(not (directory / "a").samefile(directory / "b"), "EW probe needs independent cold builds")
    builds = []
    for side in ("a", "b"):
        payload = {ext: (directory / side / f"{NAME}.{ext}").read_bytes()
                   for ext in ("bin", "elf", "ll", "asm")}
        banner = f"/out/{side}/{NAME}.elf:".encode()
        require(payload["asm"].count(banner) == 1, "EW probe disassembler banner")
        payload["asm"] = payload["asm"].replace(banner, f"/out/a/{NAME}.elf:".encode())
        builds.append(payload)
    left, right = builds
    require(left == right, "EW probe independent images disagree")
    raw, listing = left["bin"], left["asm"].decode("ascii")
    require(digest(raw) == IMAGE_PIN, "EW probe pinned image identity")
    admit_linked(left["elf"], listing, image=raw, engine="sdnn")
    code = {}
    for pc, instruction in decode(raw, listing, section="KERNEL").items():
        op = instruction["op"]
        operands = instruction["operands"].partition("<")[0].strip()
        args = tuple(arg.strip() for arg in operands.split(",")) if operands else ()
        require(op in PRODUCT_KNOWN and op not in {"mm", "mm_cfg", "l_gm2lm", "mfence", "cfg_haddr", "sync"},
                f"unexpected EW probe instruction {pc:#x} {op}")
        code[pc] = op, args
    adjustments = [int(args[2], 0) for op, args in code.values() if op == "addi" and args[:2] == ("sp", "sp")]
    frame = -min(adjustments, default=0)
    require(0 <= frame <= 512, "EW probe scalar frame extent")
    for pc, (op, args) in code.items():
        if op in BRANCHES or op == "j":
            target = pc + int(args[-1], 0)
            require(target >= 4 and target in code, "EW probe branch leaves KERNEL")
    return left, code, frame


def verify(directory):
    source = digest(Path(__file__).with_name(f"{NAME}.xpu").read_bytes())
    require(source == SOURCE_PIN, "EW probe source identity")
    payload, code, frame = load(directory)
    pointers = BASES[:3]
    cases = []
    for rows in (32, 64, 128):
        for mode in (0, 1):
            observed = walk(code, frame, (rows, mode), pointers, 0, 0, clusters=4, cores=8,
                            scalar=SCALAR, branch=BRANCHES)
            expected = list(timeline(rows, mode, pointers))
            require(observed == expected, f"EW probe {rows}×16 mode {mode}: {observed} != {expected}")
            cases.append(dict(rows=rows, mode=mode, events=len(observed)))
    bad_cases = [((r, v), pointers, 0, 0, 4, 8) for r, v in ((0, 0), (31, 0), (129, 1), (128, 2), (0xffffffff, 1))]
    bad_cases.extend(((128, 1), pointers, 0, 0, nc, nl) for nc, nl in ((4, 1), (1, 8), (1, 1)))
    bad_cases.extend(((128, 1), pointers, c, l, 4, 8) for c in range(4) for l in range(8) if c or l)
    for bad in (0, 0x1000000000, 0x1ffffffc0, 0x100000041):
        for index in range(3):
            bad_cases.append(((128, 1), (*pointers[:index], bad, *pointers[index + 1:]), 0, 0, 4, 8))
    for shape, bases, cluster, lane, clusters, cores in bad_cases:
        require(not walk(code, frame, shape, bases, cluster, lane, clusters=clusters, cores=cores,
                         scalar=SCALAR, branch=BRANCHES), "EW probe rejected configuration issued work")
    return dict(source=source,
                images={ext: digest(blob) for ext, blob in payload.items()},
                decoded_words=len(code), local_frame=frame, cases=cases, rejected_configurations=len(bad_cases))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory), indent=2))


if __name__ == "__main__":
    main()
