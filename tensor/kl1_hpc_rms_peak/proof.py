# SPDX-License-Identifier: Apache-2.0
"""Replay the combined RMS/peak kernels and the independent fastest-pack controls."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

from tensor.kl1_hpc_exact import proof as exact
from tensor.kl1_hpc_rms import contract as rms
from tensor.kl1_hpc_rms import proof as old
from tensor.kl1_hpc_simd import proof as split_pack
from tensor.kl1_hpc_simd.lowering import shape_params
from tensor.kl1_hpc_split.proof import BASES, linked, walk
from tensor.kl1_rows12.proof import Memory

from .contract import CASES, NEGATIVE, SHIFTS, fixture, references, source_digest


def schedule(name, bases, worker, shift, states):
    if name == "partial":
        if worker < rms.WIDTH // rms.TILE:
            x, gamma, stats = bases
            yield "l_gm2lm", x + worker * rms.TILE * 4, rms.TILE * 4
            yield "l_gm2lm", gamma + worker * rms.TILE * 4, rms.TILE * 4
            yield "s_lm2gm", stats + worker * 64, 64
        return
    parts = 1 << shift
    index, part = divmod(worker, parts)
    if index >= 2:
        return
    x, gamma, stats, codes, metadata = bases
    groups = 32 // parts
    group = index * 32 + part * groups
    yield "l_gm2lm", stats, rms.STATS_BYTES
    if states[index] == "certified":
        yield "l_gm2lm", x + group * 128, groups * 128
        yield "l_gm2lm", gamma + group * 128, groups * 128
    elif states[index] == "fallback":
        yield "l_gm2lm", x + index * 4096, 4096
        yield "l_gm2lm", gamma + index * 4096, 4096
    if not part:
        yield "s_lm2gm", metadata + index * 64, 64
    size = groups * 128 + (896 if group + groups == rms.ROWS else 0)
    yield "s_lm2gm", codes + group * 128, size


def stage(image, name, inputs, expected, *, shift=3, states=()):
    bases = BASES[:len(inputs) + len(expected)]
    fields = (shift,) if name == "encode" else ()
    shape = SimpleNamespace(spans=(*map(len, inputs), *map(len, expected)))
    memory = Memory(shape, bases, inputs)
    moves = steps = read_bytes = write_bytes = 0
    for worker in range(64):
        trace, count = walk(image, fields, bases, worker % 4, worker // 4, memory)
        rms.require(trace == list(schedule(name, bases, worker, shift, states)), f"{name} unexpected DMA for worker {worker}")
        moves += len(trace)
        steps += count
        read_bytes += sum(n for op, _, n in trace if op == "l_gm2lm")
        write_bytes += sum(n for op, _, n in trace if op == "s_lm2gm")
    rms.require(len(memory.written) * 4 == write_bytes == sum(map(len, expected)), "RMS peak complete independent writes")
    rms.require(tuple(map(bytes, memory.outputs.values())) == expected, f"{name} differs from exact RMS bytes")
    return dict(machine_steps=steps, dma=moves, read_bytes=read_bytes, write_bytes=write_bytes)


def reject(images):
    x, gamma = (bytes(rms.ROW.size),) * 2
    result = {}
    for name, inputs, outputs, fields in (
        ("partial", (x, gamma), (rms.STATS_BYTES,), ()),
        ("encode", (x, gamma, bytes(rms.STATS_BYTES)), (rms.CODE_BYTES, rms.META_BYTES), (3,)),
    ):
        bases = BASES[:len(inputs) + len(outputs)]
        attempts = [(fields, bases, 3, 16), (fields, bases, 4, 8)]
        if fields:
            attempts.extend(((bad,), bases, 4, 16) for bad in (0, 2, 6, 32, 0xffffffff))
        for i in range(len(bases)):
            for bad in (0, 1 << 36, 0x100000041, 0x1ffffffc0):
                attempts.append((fields, bases[:i] + (bad,) + bases[i + 1:], 4, 16))
        for values, addresses, clusters, cores in attempts:
            memory = Memory(SimpleNamespace(spans=(*map(len, inputs), *outputs)), addresses, inputs)
            events, _ = walk(images[name], values, addresses, 0, 0, memory, clusters=clusters, cores=cores)
            rms.require(not events, f"invalid {name} touched memory")
        result[name] = len(attempts)
    return result


def old_pass(images, x, gamma, previous_stats, parallel):
    (stats,), partial = old.stage(images["partial"], "partial", (BASES[0], BASES[2]), (x,), (rms.STATS_BYTES,), previous_stats)
    rms.require(stats == previous_stats, "previous fusion stats differ")
    (codes, metadata), encode = old.stage(images["encode"], "encode", BASES[:5], (x, gamma, stats),
                                          (rms.CODE_BYTES, rms.META_BYTES), stats)
    rms.require((codes, metadata) == (parallel.codes, parallel.metadata), "previous fused code differs")
    return dict(partial=partial, encode=encode)


def verify(build, old_build, exact_build, simd_build, fixtures, cases, shifts):
    images = {name: linked(build, name) for name in rms.STAGES}
    old_images = {name: linked(old_build, name) for name in rms.STAGES}
    exact_code = exact.linked(exact_build)
    params = shape_params((1, 64))
    prior = []
    records = []
    for name in cases:
        x, gamma = fixture(fixtures, name)
        ordered, parallel, stats, states, fp64 = references(x, gamma)
        sums = bytearray(stats)
        for offset in range(0, len(sums), 64):
            sums[offset + 8:offset + 16] = bytes(8)
        baseline = None
        if name not in NEGATIVE:
            baseline = exact.replay(exact_code, (1, 64, params[3]), ordered.normalized)
            rms.require(baseline["outputs"] == [rms.digest(ordered.codes), rms.digest(ordered.metadata)], "ordered pack bytes")
            prior.append((name, params, ordered.normalized))
        partial = stage(images["partial"], "partial", (x, gamma), (stats,))
        outputs = (parallel.codes, parallel.metadata)
        candidates = {shift: stage(images["encode"], "encode", (x, gamma, stats), outputs, shift=shift, states=states) for shift in shifts}
        comparisons = old_pass(old_images, x, gamma, bytes(sums), parallel)
        metrics = None
        if fp64 is not None and all(not any(ref.metadata[off + 4:off + 8]) for ref in (parallel, ordered) for off in (0, 64)):
            metrics = {arm: rms.error(fp64, rms.decode(ref.codes, ref.metadata))
                       for arm, ref in (("ordered", ordered), ("parallel", parallel))}
            rms.require(all(result["relative_l2"] <= 0.001 for result in metrics.values()), "RMS pack FP64 gate")
        records.append(dict(case=name, inputs=[rms.digest(x), rms.digest(gamma)], states=states, stats_sha256=rms.digest(stats),
                            old_stats_sha256=rms.digest(sums), norm_sha256=rms.digest(ordered.normalized),
                            ordered=list(map(rms.digest, (ordered.codes, ordered.metadata))),
                            parallel=list(map(rms.digest, outputs)), metrics=metrics, partial=partial, candidates=candidates,
                            exact=baseline, old=comparisons, unlike_codes=sum(a != b for a, b in zip(ordered.codes, parallel.codes, strict=True))))
    controls = split_pack.verify(simd_build, prior)
    for item in controls["cases"]:
        record, = [row for row in records if item["label"] == row["case"]]
        rms.require([item["codes_sha256"], item["meta_sha256"]] == record["ordered"], "split control exact output")
        record["split_pack"] = item
    return dict(schema=1, source_sha256=source_digest(), rejected=reject(images), cases=records,
                images={name: image.hashes for name, image in images.items()}, old={name: image.hashes for name, image in old_images.items()},
                simd=controls["images"], exact=exact.PINS)


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ("build", "old_build", "exact_build", "simd_build", "fixtures"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--shift", choices=SHIFTS, type=int, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.build, args.old_build, args.exact_build, args.simd_build, args.fixtures, args.case or CASES, args.shift or (3,))
    raw = (json.dumps(report, indent=2) + "\n").encode()
    with args.out.open("xb") as f:
        f.write(raw)
    print(f"{len(report['cases'])} linked RMS/peak cases, SHA-256 {rms.digest(raw)}")


if __name__ == "__main__":
    main()
