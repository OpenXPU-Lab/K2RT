# SPDX-License-Identifier: Apache-2.0
"""Read every linked CL instruction and verify striped state against the ordered control."""

from argparse import ArgumentParser
import json
from pathlib import Path
from struct import unpack_from
from types import SimpleNamespace

from tensor.kl1_hpc_attn_dot.proof import OPS as DOT_OPS, sources as dot_sources
from tensor.kl1_hpc_simd.linked import linked, walk
from tensor.kl1_hpc_split.proof import BASES, digest
from tensor.kl1_hpc_split128.contract import CAPTURES, CASES, HEAD_BYTES, SLOTS, STATE, compare, fixture, require
from tensor.kl1_hpc_tile.proof import schedule as tile_schedule
from tensor.kl1_paged13.contract import fingerprint
from tensor.kl1_rows12.proof import Memory

from .contract import HEADER_BYTES, STRIPE_SHIFTS, Layout, sources


OPS = {"split": DOT_OPS["dot"], "merge": DOT_OPS["merge"]}


def split_schedule(shape, inputs, layout, bases, worker):
    start = bases[-1]
    for op, address, size in tile_schedule(shape, inputs, layout.shift, bases, worker):
        if op == "l_gm2lm":
            yield op, address, size
            continue
        job = (address - start) // STATE.size
        yield op, start + layout.header(job), HEADER_BYTES
        for stripe in range(layout.stripes):
            yield op, start + layout.body(job, stripe), layout.stripe_bytes


def merge_schedule(layout, scratch, bases, worker):
    source, output = bases
    for job in range(worker, layout.queries * SLOTS * layout.stripes, 64):
        head, stripe = divmod(job, layout.stripes)
        query, slot = divmod(head, SLOTS)
        if slot < layout.heads:
            compact = query * layout.heads + slot
            start = layout.header(compact * layout.splits)
            yield "l_gm2lm", source + start, layout.splits * HEADER_BYTES
            active = tuple(unpack_from("<I", scratch, start + split * HEADER_BYTES + 8)[0] for split in range(layout.splits))
            if 1 in active and max(active) == 1:
                yield "l_gm2lm", source + layout.plane(compact, stripe), layout.splits * layout.stripe_bytes
        yield "s_lm2gm", output + head * HEAD_BYTES + stripe * layout.stripe_bytes, layout.stripe_bytes


def run_stage(image, inputs, bases, fields, span, schedule):
    memory = Memory(SimpleNamespace(spans=(*map(len, inputs), span)), bases, inputs)
    steps = vectors = transfers = reads = writes = max_steps = 0
    for worker in range(64):
        events, used, vector_steps = walk(image, fields, bases, worker % 4, worker // 4, memory)
        require(events == list(schedule(worker)), f"D128 stripe worker {worker} differs from independent DMA schedule")
        steps += used
        max_steps = max(max_steps, used)
        vectors += vector_steps
        transfers += len(events)
        reads += sum(n for op, _, n in events if op == "l_gm2lm")
        writes += sum(n for op, _, n in events if op == "s_lm2gm")
    require(writes == len(memory.written) * 4 == span, "D128 striped fresh output coverage")
    result, = memory.outputs.values()
    return bytes(result), dict(steps=steps, max_worker_steps=max_steps, vector_steps=vectors, transfers=transfers,
                               read_bytes=reads, write_bytes=writes)


def invalid(name, image):
    shape, _, inputs, _ = fixture("diag")
    layout = Layout(shape.queries, shape.heads, 4, 2)
    if name == "split":
        fields, bases, span = (*shape.scalars, 4, 2), BASES[:5], layout.size
        bad = ((0, 0), (0, 33), (1, 2), (2, 3), (3, 0), (3, 4097), (4, 0), (4, 513), (5, 2), (6, 2), (6, 7))
    else:
        fields, bases, span = (shape.queries, shape.heads, 4, 2), BASES[4:], shape.spans[-1]
        inputs = (bytes(layout.size),)
        bad = ((0, 0), (0, 33), (1, 0), (1, 2), (1, 3), (1, 5), (2, 2), (2, 7))
    bad += tuple((len(fields) - 1, value) for value in (0, 1, 4, 32))
    attempts = [(fields[:i] + (value,) + fields[i + 1:], bases, 0, 4, 16) for i, value in bad]
    attempts.extend(((fields, bases, 0, 3, 16), (fields, bases, 0, 4, 8), (fields, bases, 4, 4, 16)))
    for i in range(len(bases)):
        for value in (0, 1 << 36, 0x100000041, 0x1ffffffc0):
            attempts.append((fields, bases[:i] + (value,) + bases[i + 1:], 0, 4, 16))
    for values, addresses, cluster, clusters, cores in attempts:
        memory = Memory(SimpleNamespace(spans=(*map(len, inputs), span)), addresses, inputs)
        moves, _, vectors = walk(image, values, addresses, cluster, 0, memory, clusters=clusters, cores=cores)
        require(not moves and not vectors, "D128 striped malformed launch reached device memory or SIMD")
    return len(attempts)


def verify(build, dot_build, dot_proof, cases, captures):
    proof = json.loads(dot_proof.read_bytes())
    require(proof["schema"] == 1 and proof["sources"] == dot_sources(), "D128 exact dot reference source")
    images = {name: linked(build, name, ops, reuse_helper=True) for name, ops in OPS.items()}
    baseline = {name: linked(dot_build, name, DOT_OPS[name], reuse_helper=name == "merge") for name in ("dot", "merge")}
    require(all(baseline[name].hashes == proof["images"][name] for name in baseline), "D128 exact dot control identity")
    rows = []
    for name in cases:
        shape, visible, inputs, expected = fixture(name, captures)
        shift = 6 if name in CAPTURES and shape.heads == 1 else 4
        baseline_case, = [case for case in proof["cases"] if case["case"] == name and case["shift"] == shift]
        require(baseline_case["shape"] == list(shape.scalars) and tuple(baseline_case["input_sha256"]) == fingerprint(inputs)
                and baseline_case["reference_sha256"] == digest(expected), "D128 striped exact input and independent oracle")
        results = {}
        for stripe_shift in STRIPE_SHIFTS:
            layout = Layout(shape.queries, shape.heads, shift, stripe_shift)
            split_bases, merge_bases = BASES[:5], BASES[4:]
            scratch, partial = run_stage(images["split"], inputs, split_bases, (*shape.scalars, shift, stripe_shift),
                                         layout.size, lambda worker: split_schedule(shape, inputs, layout, split_bases, worker))
            require(digest(layout.ordered_state(scratch)) == baseline_case["scratch_sha256"], "D128 reconstructed segment state bytes")
            out, merge = run_stage(images["merge"], (scratch,), merge_bases, (shape.queries, shape.heads, shift, stripe_shift),
                                   shape.spans[-1], lambda worker: merge_schedule(layout, scratch, merge_bases, worker))
            require(digest(out) == baseline_case["output_sha256"], "D128 striped merge differs bitwise")
            results[stripe_shift] = dict(scratch_sha256=digest(scratch), split=partial, merge=merge,
                                         reference=compare(shape, expected, out))
        rows.append(dict(case=name, shape=shape.scalars, visible=visible, shift=shift, input_sha256=fingerprint(inputs),
                         reference_sha256=digest(expected), output_sha256=baseline_case["output_sha256"],
                         scratch_sha256=baseline_case["scratch_sha256"], layouts=results, original=baseline_case["stages"]))
    return dict(schema=1, sources=sources(), baseline={name: image.hashes for name, image in baseline.items()},
                images={name: image.hashes for name, image in images.items()},
                rejected={name: invalid(name, image) for name, image in images.items()}, cases=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for argument in ("build", "dot_build", "dot_proof"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--case", choices=CASES, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.build, args.dot_build, args.dot_proof, args.case, args.captures)
    raw = (json.dumps(report, indent=2) + "\n").encode()
    with args.out.open("xb") as f:
        f.write(raw)
    print(f"{len(report['cases'])} D128 striped merge cases, SHA-256 {digest(raw)}")


if __name__ == "__main__":
    main()
