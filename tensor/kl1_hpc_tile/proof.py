# SPDX-License-Identifier: Apache-2.0
"""Check both tile split images against the exact original many state and output."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path

from tensor.kl1_hpc_simd.linked import linked, walk
from tensor.kl1_hpc_split.contract import page_range
from tensor.kl1_hpc_split.proof import BASES, Memory, _finite, digest
from tensor.kl1_hpc_split128.contract import CAPTURES, CASES, HEAD_BYTES, STATE, compare, fixture, read_meta, require
from tensor.kl1_hpc_split128.proof import stage
from tensor.kl1_hpc_split128_many.contract import inspect_scratch, scratch_span, source_digest as many_source, splits_for
from tensor.kl1_hpc_split128_many.proof import linked_many, schedule_merge
from tensor.kl1_paged13.contract import LINE_WORDS, MAX_QUERY, PAGE, SLOTS, fingerprint


OPS = {"scalar": (), "simd": ("svmul_s", "vvadd_s")}
PACKET = 8


def source_digest():
    return digest(Path(__file__).with_name("tile.xpu").read_bytes())


def schedule(shape, inputs, shift, bases, worker):
    lengths, pages = read_meta(shape, inputs)
    q, k, v, meta, scratch = bases
    splits = splits_for(shift)
    for job in range(worker, shape.queries * shape.heads * splits, 64):
        compact_head, segment = divmod(job, splits)
        query, head = divmod(compact_head, shape.heads)
        visible = lengths[query]
        yield "l_gm2lm", meta + query // LINE_WORDS * 64, 64
        logical = page_range(visible, segment, splits)
        if 0 < visible <= shape.context and logical:
            query_offset = (query * SLOTS + head) * HEAD_BYTES
            yield "l_gm2lm", q + query_offset, HEAD_BYTES
            good = _finite(inputs[0], query_offset, HEAD_BYTES)
            for page in logical:
                if not good:
                    break
                physical = pages[page]
                if shape.paged and (page == logical.start or page % LINE_WORDS == 0):
                    yield "l_gm2lm", meta + MAX_QUERY * 4 + page // LINE_WORDS * 64, 64
                if physical >= shape.pool:
                    break
                count = min(PAGE, visible - page * PAGE)
                for offset in range(0, count, PACKET):
                    tokens = min(PACKET, count - offset)
                    start = shape.cache_offset(shape.kv_head(head), physical, offset)
                    size = tokens * HEAD_BYTES
                    yield "l_gm2lm", k + start, size
                    yield "l_gm2lm", v + start, size
                    good = _finite(inputs[1], start, size) and _finite(inputs[2], start, size)
                    if not good:
                        break
        yield "s_lm2gm", scratch + job * STATE.size, STATE.size


def split(image, shape, inputs, shift):
    bases = BASES[:5]
    memory = Memory(inputs, bases, scratch_span(shape, shift), STATE.size)
    machine_steps = vector_steps = transfers = kv_bytes = 0
    for worker in range(64):
        events, instructions, vectors = walk(image, (*shape.scalars, shift), bases, worker % 4, worker // 4, memory)
        require(events == list(schedule(shape, inputs, shift, bases, worker)), "tile split linked DMA schedule")
        machine_steps += instructions
        vector_steps += vectors
        transfers += len(events)
        for operation, start, size in events:
            if operation == "l_gm2lm" and any(base <= start < base + size_gm for base, size_gm in
                                             zip(bases[1:3], shape.spans[1:3], strict=True)):
                kv_bytes += size
    require(len(memory.writers) * STATE.size == len(memory.output), "D128 tile incomplete scratch")
    return bytes(memory.output), dict(dma=transfers, kv_bytes=kv_bytes, machine_steps=machine_steps, vector_steps=vector_steps)


def reject(image):
    shape, _, inputs, _ = fixture("diag")
    original, bases = (*shape.scalars, 4), BASES[:5]
    memory = Memory(inputs, bases, scratch_span(shape, 4), STATE.size)
    wrong = ((0, 0), (0, 33), (1, 2), (2, 3), (3, 0), (3, 4097), (4, 0), (4, 513), (5, 2), (6, 2), (6, 7))
    attempts = [(original[:i] + (wrong_value,) + original[i + 1:], bases, 0, 4, 16) for i, wrong_value in wrong]
    for i in range(len(bases)):
        for address in (0, bases[i] + 4, 1 << 36, 0x1ffffffc0):
            attempts.append((original, bases[:i] + (address,) + bases[i + 1:], 0, 4, 16))
    attempts.extend(((original, bases, 0, 3, 16), (original, bases, 0, 4, 8), (original, bases, 4, 4, 16)))
    for fields, pointers, cluster, clusters, cores in attempts:
        events, _, vectors = walk(image, fields, pointers, cluster, 0, memory, clusters=clusters, cores=cores)
        require(not events and not vectors, "malformed D128 tile launched memory or vector instructions")
    return len(attempts)


def verify(build, many_build, previous_proof, cases, captures):
    prior = json.loads(previous_proof.read_bytes())
    require(prior["schema"] == 1 and prior["source_sha256"] == many_source(), "original many proof identity")
    images = {name: linked(build, name, ops) for name, ops in OPS.items()}
    merge = linked_many(many_build, "merge")
    require(merge.hashes == prior["images"]["merge"], "original many merge image identity")
    rows = []
    for name in cases:
        shape, lengths, inputs, reference = fixture(name, captures)
        shift = 6 if shape.heads == 1 and name in CAPTURES else 4
        expected, = [item for item in prior["cases"] if item["case"] == name and item["shift"] == shift]
        require(expected["shape"] == list(shape.scalars) and tuple(expected["input_sha256"]) == fingerprint(inputs)
                and digest(reference) == expected["reference_sha256"], "exact original input or reference differs")
        stats = {}
        for arm, image in images.items():
            scratch, stats[arm] = split(image, shape, inputs, shift)
            require(digest(scratch) == expected["scratch_sha256"], f"{arm} partial states differ from original many")
        bases = BASES[4:]
        output = Memory((scratch,), bases, shape.spans[-1], HEAD_BYTES)
        stats["merge"] = stage({"merge": merge}, "merge", (shape.queries, shape.heads, shift), bases, output,
                               partial(schedule_merge, shape, shift, bases, scratch))
        require(digest(output.output) == expected["output_sha256"], "tile final words differ from original many")
        rows.append(dict(case=name, shape=shape.scalars, visible=lengths, shift=shift, input_sha256=fingerprint(inputs),
                         reference_sha256=digest(reference), scratch_sha256=digest(scratch), output_sha256=digest(output.output),
                         stats=stats, original=expected["stages"]["split"], states=inspect_scratch(shape, shift, inputs, scratch),
                         reference=compare(shape, reference, output.output)))
    return dict(schema=1, source_sha256=source_digest(), original=prior["images"]["split"], merge=merge.hashes,
                images={name: image.hashes for name, image in images.items()},
                rejected={name: reject(image) for name, image in images.items()}, cases=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("build", "many_build", "previous_proof"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--case", choices=CASES, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.build, args.many_build, args.previous_proof, args.case, args.captures)
    payload = (json.dumps(report, indent=2) + "\n").encode()
    with args.out.open("xb") as f:
        f.write(payload)
    print(f"{len(report['cases'])} linked D128 tile cases, SHA-256 {digest(payload)}")


if __name__ == "__main__":
    main()
