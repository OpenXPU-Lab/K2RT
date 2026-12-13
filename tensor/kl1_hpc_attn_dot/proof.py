# SPDX-License-Identifier: Apache-2.0
"""Admission and byte replay for D128 QK and merge vector arithmetic."""

from argparse import ArgumentParser
import json
from pathlib import Path

from tensor.kl1_hpc_simd.linked import linked, walk
from tensor.kl1_hpc_split.proof import BASES, Memory, digest
from tensor.kl1_hpc_split128.contract import CAPTURES, CASES, HEAD_BYTES, compare, fixture, require
from tensor.kl1_hpc_split128.proof import stage as scalar_stage
from tensor.kl1_hpc_split128_many.contract import inspect_scratch, scratch_span
from tensor.kl1_hpc_split128_many.proof import linked_many, schedule_merge
from tensor.kl1_hpc_tile import proof as tile
from tensor.kl1_paged13.contract import fingerprint


OPS = {"dot": ("vvmul_s", "svmul_s", "vvadd_s"), "dot8": ("vvmul_s", "svmul_s", "vvadd_s"),
       "merge": ("svmul_s", "vvadd_s")}


def sources():
    return {name: digest(Path(__file__).with_name(name + ".xpu").read_bytes()) for name in ("dot", "merge")}


def merge(image, shape, shift, scratch):
    bases = BASES[4:]
    memory = Memory((scratch,), bases, shape.spans[-1], HEAD_BYTES)
    steps = commands = vector_steps = 0
    for worker in range(64):
        trace, count, vectors = walk(image, (shape.queries, shape.heads, shift), bases, worker % 4, worker // 4, memory)
        target = schedule_merge(shape, shift, bases, scratch, worker)
        require(trace == list(target), f"D128 vector merge DMA differs for worker {worker}")
        steps += count
        commands += len(trace)
        vector_steps += vectors
    require(len(memory.writers) * HEAD_BYTES == len(memory.output), "D128 vector merge incomplete output")
    return bytes(memory.output), dict(machine_steps=steps, dma=commands, vector_steps=vector_steps)


def reject_merge(image):
    shape, _, _, _ = fixture("diag")
    original, bases = (shape.queries, shape.heads, 4), BASES[4:]
    memory = Memory((bytes(scratch_span(shape, 4)),), bases, shape.spans[-1], HEAD_BYTES)
    invalid = ((0, 0), (0, 33), (1, 0), (1, 2), (1, 3), (1, 5), (2, 2), (2, 7))
    cases = [(original[:i] + (bad,) + original[i + 1:], bases, 4, 16) for i, bad in invalid]
    cases.extend(((original, bases, 3, 16), (original, bases, 4, 8)))
    for i in range(2):
        for bad in (0, 1 << 36, 0x100000041, 0x1ffffffc0):
            cases.append((original, bases[:i] + (bad,) + bases[i + 1:], 4, 16))
    for fields, addresses, clusters, cores in cases:
        events, _, vectors = walk(image, fields, addresses, 0, 0, memory, clusters=clusters, cores=cores)
        require(not events and not vectors, "D128 vector merge malformed launch reached memory")
    return len(cases)


def verify(build, tile_build, many_build, tile_proof, cases, captures, dot8):
    prior = json.loads(tile_proof.read_bytes())
    require(prior["schema"] == 1 and prior["source_sha256"] == tile.source_digest(), "confirmed tile source identity")
    control = linked(tile_build, "simd", tile.OPS["simd"])
    old_merge = linked_many(many_build, "merge")
    require(control.hashes == prior["images"]["simd"] and old_merge.hashes == prior["merge"], "confirmed control image identity")
    images = {name: linked(build, name, OPS[name], reuse_helper=name == "merge") for name in (("dot", "dot8", "merge") if dot8 else ("dot", "merge"))}
    rows = []
    for name in cases:
        shape, visible, inputs, reference = fixture(name, captures)
        shift = 6 if shape.heads == 1 and name in CAPTURES else 4
        base, = [x for x in prior["cases"] if x["case"] == name and x["shift"] == shift]
        require(base["shape"] == list(shape.scalars) and base["visible"] == list(visible)
                and tuple(base["input_sha256"]) == fingerprint(inputs) and base["reference_sha256"] == digest(reference),
                "D128 confirmed input identity")
        exact_scratch, stats = tile.split(images["dot"], shape, inputs, shift)
        require(digest(exact_scratch) == base["scratch_sha256"], "four-lane SIMD QK must preserve exact partial states")
        output, merge_stats = merge(images["merge"], shape, shift, exact_scratch)
        require(digest(output) == base["output_sha256"], "vector merge must preserve original output bytes")
        results = dict(dot=stats, merge=merge_stats)
        alternate = None
        if dot8:
            alternate_scratch, results["dot8"] = tile.split(images["dot8"], shape, inputs, shift)
            changed, results["merge_dot8"] = merge(images["merge"], shape, shift, alternate_scratch)
            bases = BASES[4:]
            control_output = Memory((alternate_scratch,), bases, shape.spans[-1], HEAD_BYTES)
            scalar_stage({"old": old_merge}, "old", (shape.queries, shape.heads, shift), bases, control_output,
                         lambda worker: schedule_merge(shape, shift, bases, alternate_scratch, worker))
            require(changed == bytes(control_output.output), "alternate dot merge vector/scalar equivalence")
            alternate = dict(scratch_sha256=digest(alternate_scratch), output_sha256=digest(changed),
                             metrics=compare(shape, reference, changed), counts=inspect_scratch(shape, shift, inputs, alternate_scratch))
        rows.append(dict(case=name, shape=shape.scalars, visible=visible, shift=shift, input_sha256=fingerprint(inputs),
                         reference_sha256=digest(reference), scratch_sha256=digest(exact_scratch), output_sha256=digest(output),
                         reference=compare(shape, reference, output), alternate=alternate, stages=results, original=base["stats"]))
    return dict(schema=1, sources=sources(), tile=control.hashes, original_merge=old_merge.hashes,
                images={name: image.hashes for name, image in images.items()}, rejected={
                    name: reject_merge(image) if name == "merge" else tile.reject(image) for name, image in images.items()}, cases=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("build", "tile_build", "many_build", "tile_proof"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--case", choices=CASES, action="append", required=True)
    parser.add_argument("--dot8", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.build, args.tile_build, args.many_build, args.tile_proof, args.case, args.captures, args.dot8)
    raw = (json.dumps(report, indent=2) + "\n").encode()
    with args.out.open("xb") as f:
        f.write(raw)
    print(f"{len(report['cases'])} D128 dot/merge cases, SHA-256 {digest(raw)}")


if __name__ == "__main__":
    main()
