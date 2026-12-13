# SPDX-License-Identifier: Apache-2.0
"""Replay partitioned peak, scalar bias and SIMD bias against exact packed bytes."""

from argparse import ArgumentParser
import json
from pathlib import Path
from struct import unpack_from
from types import SimpleNamespace

from tensor.kl1_hpc_exact.contract import fixture
from tensor.kl1_hpc_split.proof import BASES
from tensor.kl1_rows12.proof import Memory

from .contract import EXACT, SLICES, STAGES, WIDTH, digest, reference, require, source_digest, spans
from .linked import linked, walk


def peak_moves(params, bases, worker):
    m, groups, peak_shift, _ = params
    source, partials = bases
    tiles = (m * (groups // SLICES)) << peak_shift
    if worker < tiles:
        size = 4096 >> peak_shift
        yield "l_gm2lm", source + size * worker, size
        yield "s_lm2gm", partials + worker * 64, 64


def encoding_moves(params, bases, worker, expected_meta):
    m, groups, peak_shift, pack_shift = params
    source, partials, codes, meta = bases
    slices = groups // SLICES
    parts = 1 << pack_shift
    if worker >= m * slices * parts:
        return
    pair, part = divmod(worker, parts)
    stripe, token = divmod(pair, m)
    index = token * slices + stripe
    count = SLICES // parts
    first = stripe * SLICES + part * count
    peak_bytes = 64 << peak_shift
    yield "l_gm2lm", partials + index * peak_bytes, peak_bytes
    if part == 0:
        yield "s_lm2gm", meta + index * 64, 64
    if unpack_from("<I", expected_meta, index * 64 + 4)[0] == 0:
        yield "l_gm2lm", source + index * 4096 + part * count * 128, count * 128
    if m == 1:
        yield "s_lm2gm", codes + first * 128, count * 128
    else:
        for offset in range(count):
            yield "s_lm2gm", codes + ((first + offset) * m + token) * 128, 128
    if token == 0 and first + count == groups:
        yield "s_lm2gm", codes + groups * m * 128, (32 - m * 4) * 32


def verify_stage(image, name, params, source, expected, *, metadata):
    vectors = reads = writes = dm_count = steps = 0
    if name == "peak":
        fields, bases = params[:3], BASES[:2]
    else:
        fields, bases = params, BASES[:4]
    spec = SimpleNamespace(spans=(*map(len, source), *map(len, expected)))
    memory = Memory(spec, bases, source)
    for worker in range(64):
        events, used, simd = walk(image, fields, bases, worker % 4, worker // 4, memory)
        moves = peak_moves(params, bases, worker) if name == "peak" else encoding_moves(params, bases, worker, metadata)
        require(events == list(moves), f"{name} worker {worker} unreviewed DMA schedule")
        vectors += simd
        reads += sum(size for op, _, size in events if op == "l_gm2lm")
        writes += sum(size for op, _, size in events if op == "s_lm2gm")
        dm_count += len(events)
        steps += used
    require(writes == len(memory.written) * 4 == sum(map(len, expected)), f"{name} writes every expected byte once")
    output = tuple(bytes(blob) for blob in memory.outputs.values())
    require(output == expected, f"{name} linked replay differs from independent byte reference")
    active = sum(unpack_from("<I", metadata, i + 4)[0] == 0 for i in range(0, len(metadata), 64))
    target = active * (WIDTH // 8) * (3 if params[0] == 4 else 2) if name == "simd" else 0
    require(vectors == target, f"{name} expected dynamic SIMD operation count {target}, got {vectors}")
    return dict(gm_read_bytes=reads, gm_write_bytes=writes, dma_commands=dm_count, steps=steps, vector_steps=vectors)


def reject(images):
    params = (4, 64, 2, 3)
    source, partial, codes, meta = spans(params)
    malformed = ((0, 0), (0, 2), (1, 0), (1, 63), (1, 193), (2, 6), (2, 4), (3, 6), (3, 4))
    output = {}
    for name, image in images.items():
        nfields = 3 if name == "peak" else 4
        fields = params[:nfields]
        args = BASES[:2] if name == "peak" else BASES[:4]
        inp = (bytes(source),) if name == "peak" else (bytes(source), bytes(partial))
        spec = SimpleNamespace(spans=(source, partial) if name == "peak" else (source, partial, codes, meta))
        attempts = [(fields[:i] + (bad,) + fields[i + 1:], args, 4, 16) for i, bad in malformed if i < nfields]
        attempts.extend(((fields, args, 3, 16), (fields, args, 4, 8)))
        for slot in range(len(args)):
            for bad in (0, 1 << 36, 0x100000041, 0x1ffffffc0):
                attempts.append((fields, args[:slot] + (bad,) + args[slot + 1:], 4, 16))
        for chosen, bases, clusters, cores in attempts:
            memory = Memory(spec, bases, inp)
            moves, _, vectors = walk(image, chosen, bases, 0, 0, memory, clusters=clusters, cores=cores)
            require(not moves and not vectors, f"{name} malformed configuration reached DMA or SIMD")
        output[name] = len(attempts)
    return output


def verify(build, entries):
    images = {name: linked(build, name) for name in STAGES}
    rejected = reject(images)
    records = []
    for label, params, raw in entries:
        partials, codes, metadata = reference(raw, params)
        results = {"peak": verify_stage(images["peak"], "peak", params, (raw,), (partials,), metadata=metadata)}
        for name in ("scalar", "simd"):
            results[name] = verify_stage(images[name], name, params, (raw, partials), (codes, metadata), metadata=metadata)
        require(all(results["scalar"][key] == results["simd"][key] for key in ("gm_read_bytes", "gm_write_bytes", "dma_commands")),
                "SIMD and scalar encoders use the same layout and transfer schedule")
        records.append(dict(label=label, params=params, input_sha256=digest(raw), codes_sha256=digest(codes),
                            meta_sha256=digest(metadata), peaks_sha256=digest(partials), stages=results))
    return dict(schema=1, source_sha256=source_digest(), baseline_sha256=EXACT, rejected=rejected,
                images={name: image.hashes for name, image in images.items()}, cases=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--case", choices=("ties", "rails", "invalid"), action="append")
    parser.add_argument("--shape", type=int, nargs=4, action="append")
    parser.add_argument("--raw", type=Path, help="one raw source shared by all supplied shapes")
    parser.add_argument("--label", default="capture")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    shapes = args.shape or ((1, 64, 3, 5), (4, 64, 2, 3))
    if args.raw is None:
        cases = args.case or ("ties", "rails", "invalid")
        entries = [(c, tuple(p), fixture(c, *p[:2])) for c in cases for p in shapes]
    else:
        entries = [(args.label, tuple(p), args.raw.read_bytes()) for p in shapes]
    report = verify(args.build, entries)
    encoded = json.dumps(report, indent=2) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(encoded)
        print(f"{len(report['cases'])} linked SIMD cases, SHA-256 {digest(encoded.encode('utf-8'))}")


if __name__ == "__main__":
    main()
