# SPDX-License-Identifier: Apache-2.0
"""Prove the parallel RMSNorm packing images against independent byte references."""

from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path
from struct import unpack_from
from types import SimpleNamespace

from tensor.kl1_hpc_split.proof import BASES, linked, walk
from tensor.kl1_rows12.proof import Memory

from .contract import (CASES, CHUNK, CODE_BYTES, GROUP, META_BYTES, PACK_PIN, RMS_PIN, ROW, ROWS, STAGES, STATS_BYTES,
                       TILE, WIDTH, add, bias_negative_controls, calculate, decode, digest, error, fixture, require,
                       source_digest)


def expected(name, bases, work, stats):
    if name == "partial":
        if work >= WIDTH // TILE:
            return []
        x, scratch = bases
        return [("l_gm2lm", x + work * TILE * 4, TILE * 4), ("s_lm2gm", scratch + work * 64, 64)]
    if work >= WIDTH // CHUNK:
        return []
    x, gamma, scratch, codes, meta = bases
    transfers = [("l_gm2lm", scratch, STATS_BYTES)]
    partials = [unpack_from("<fI", stats, offset) for offset in range(0, STATS_BYTES, 64)]
    total = 0.0
    for value, _ in partials:
        total = add(total, value)
    if isfinite(total) and all(status == 0 for _, status in partials):
        transfers.extend(("l_gm2lm", base + work * CHUNK * 4, CHUNK * 4) for base in (x, gamma))
    transfers.append(("s_lm2gm", meta + work * 64, 64))
    first = work * CHUNK // GROUP
    transfers.extend(("s_lm2gm", codes + row * 128, 128 if row < ROWS - 1 else 1024)
                     for row in range(first, first + CHUNK // GROUP))
    return transfers


def stage(image, name, bases, inputs, outputs, stats):
    spans = (*map(len, inputs), *outputs)
    memory = Memory(SimpleNamespace(spans=spans), bases, inputs)
    events = operations = 0
    for cluster in range(4):
        for lane in range(16):
            issued, steps = walk(image, (), bases, cluster, lane, memory)
            require(issued == expected(name, bases, lane * 4 + cluster, stats), f"RMS {name} unexpected linked DMA")
            events += len(issued)
            operations += steps
    require(len(memory.written) * 4 == sum(outputs), f"RMS {name} incomplete output coverage")
    return [bytes(payload) for payload in memory.outputs.values()], dict(machine_steps=operations, dma=events)


def malformed(images, x, gamma):
    counts = {}
    for name, bases, inp, sizes in (
        ("partial", (BASES[0], BASES[2]), (x,), (STATS_BYTES,)),
        ("encode", BASES[:5], (x, gamma, bytes(STATS_BYTES)), (CODE_BYTES, META_BYTES)),
    ):
        attempts = [(bases, 1, 16), (bases, 4, 8)]
        for slot in range(len(bases)):
            for bad in (0, 0x101000044, 0x2ffffffc0, 0x10000000100):
                attempts.append((bases[:slot] + (bad,) + bases[slot + 1:], 4, 16))
        for addresses, clusters, cores in attempts:
            memory = Memory(SimpleNamespace(spans=(*map(len, inp), *sizes)), addresses, inp)
            events, _ = walk(images[name], (), addresses, 0, 0, memory, clusters=clusters, cores=cores)
            require(not events, f"RMS {name} malformed launch touched memory")
        counts[name] = len(attempts)
    return counts


def verify(build, directory, cases):
    images = {name: linked(build, name) for name in STAGES}
    probes = bias_negative_controls()
    rejection = malformed(images, *fixture(directory, "decode"))
    records = []
    for name in cases:
        x, gamma = fixture(directory, name)
        base, candidate, stats, real = calculate(x, gamma)
        (partial,), stats_facts = stage(images["partial"], "partial", (BASES[0], BASES[2]), (x,), (STATS_BYTES,), stats)
        require(partial == stats, f"RMS {name} FP32 partial records differ from independent arithmetic")
        (codes, metadata), encode_facts = stage(images["encode"], "encode", BASES[:5], (x, gamma, partial),
                                                (CODE_BYTES, META_BYTES), stats)
        require(codes == candidate.codes and metadata == candidate.metadata, f"RMS {name} packed output differs")
        metrics = {}
        if real is not None and all(unpack_from("<I", metadata, offset + 4)[0] == 0 for offset in range(0, META_BYTES, 64)):
            for key, result in (("ordered", base), ("parallel", candidate)):
                metrics[key] = dict(norm=error(real, ROW.unpack(result.normalized)),
                                    encoded=error(real, decode(result.codes, result.metadata)))
                require(metrics[key]["encoded"]["relative_l2"] <= 0.001, "RMS coded output exceeds FP64 L2 gate")
        records.append(dict(case=name, inputs=[digest(x), digest(gamma)], stats_sha256=digest(stats),
                            baseline=dict(norm=digest(base.normalized), codes=digest(base.codes), metadata=digest(base.metadata)),
                            candidate=dict(norm=digest(candidate.normalized), codes=digest(codes), metadata=digest(metadata)),
                            matching_codes=sum(a == b for a, b in zip(base.codes, candidate.codes, strict=True)),
                            metrics=metrics, stages=dict(partial=stats_facts, encode=encode_facts)))
    return dict(schema=1, source_sha256=source_digest(), bias_rounding_probes=probes, rejected=rejection,
                reference_images={"rms": RMS_PIN, "pack": PACK_PIN},
                images={name: image.hashes for name, image in images.items()}, cases=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    record = verify(args.build, args.fixtures, args.case or CASES)
    encoded = json.dumps(record, indent=2) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(encoded)
        print(f"{len(record['cases'])} RMS linked cases, SHA-256 {digest(encoded.encode('utf-8'))}")


if __name__ == "__main__":
    main()
