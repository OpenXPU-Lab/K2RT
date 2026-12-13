# SPDX-License-Identifier: Apache-2.0
"""Admit and replay D32 compact split and bounded SIMD merge images."""

from argparse import ArgumentParser
import json
from pathlib import Path

from tensor.kl1_hpc_simd.linked import linked, walk
from tensor.kl1_hpc_split.contract import CASES, STATE, compare_full, fixture, page_range
from tensor.kl1_hpc_split.proof import BASES, Memory, _finite, digest, linked as old_linked, source_digest as old_source
from tensor.kl1_paged13.contract import HEAD_BYTES, LINE_WORDS, MAX_QUERY, PAGE, SLOTS, TILE, U32, fingerprint, input_metadata

from .contract import BATCH, SHIFTS, expand, scratch_span, source_digest, splits_for


OPS = {"split": (), "merge": ("svmul_s", "vvadd_s")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def schedule_split(shape, inputs, shift, bases, worker):
    lengths, pages = input_metadata(shape, inputs)
    splits = splits_for(shift)
    q, k, v, meta, scratch = bases
    for job in range(worker, shape.queries * shape.heads * splits, 64):
        active_head, split = divmod(job, splits)
        row, head = divmod(active_head, shape.heads)
        q_offset = (row * SLOTS + head) * HEAD_BYTES
        visible = lengths[row]
        yield "l_gm2lm", meta + row // LINE_WORDS * 64, 64
        if 0 < visible <= shape.context and (logical := page_range(visible, split, splits)):
            yield "l_gm2lm", q + q_offset, HEAD_BYTES
            clean = _finite(inputs[0], q_offset, HEAD_BYTES)
            for page in logical:
                if not clean:
                    break
                physical = pages[page]
                if shape.paged and (page == logical.start or page % LINE_WORDS == 0):
                    yield "l_gm2lm", meta + MAX_QUERY * U32.size + page // LINE_WORDS * 64, 64
                if physical >= shape.pool:
                    break
                count = min(PAGE, visible - page * PAGE)
                for first in range(0, count, TILE):
                    rows = min(TILE, count - first)
                    offset = shape.cache_offset(shape.kv_head(head), physical, first)
                    yield "l_gm2lm", k + offset, rows * HEAD_BYTES
                    yield "l_gm2lm", v + offset, rows * HEAD_BYTES
                    clean = _finite(inputs[1], offset, rows * HEAD_BYTES) and _finite(inputs[2], offset, rows * HEAD_BYTES)
                    if not clean:
                        break
        yield "s_lm2gm", scratch + job * STATE.size, STATE.size


def schedule_merge(shape, shift, bases, worker):
    scratch, y = bases
    splits = splits_for(shift)
    for job in range(worker, shape.queries * SLOTS, 64):
        query, head = divmod(job, SLOTS)
        if head < shape.heads:
            start = (query * shape.heads + head) * splits
            for first in range(0, splits, BATCH):
                yield "l_gm2lm", scratch + (start + first) * STATE.size, min(splits - first, BATCH) * STATE.size
        yield "s_lm2gm", y + job * HEAD_BYTES, HEAD_BYTES


def stage(image, inputs, bases, fields, sizes, schedule):
    memory = Memory(inputs, bases, *sizes)
    steps = vectors = transfers = longest = 0
    for worker in range(64):
        trace, count, simd = walk(image, fields, bases, worker % 4, worker // 4, memory)
        require(trace == list(schedule(worker)), f"D32 compact linked DMA worker {worker}")
        longest = max(longest, count)
        steps += count
        vectors += simd
        transfers += len(trace)
    require(len(memory.writers) * sizes[1] == sizes[0], "D32 compact complete writes")
    return bytes(memory.output), dict(machine_steps=steps, max_worker_steps=longest, vector_steps=vectors, dma_events=transfers)


def check_states(shape, inputs, shift, scratch):
    lengths, pages = input_metadata(shape, inputs)
    splits = splits_for(shift)
    counts = [0, 0, 0]
    for j in range(shape.queries * shape.heads * splits):
        active, split = divmod(j, splits)
        row, head = divmod(active, shape.heads)
        visible = lengths[row]
        status = 0
        if visible > shape.context:
            status = 2
        elif logical := page_range(visible, split, splits):
            status = 1 if _finite(inputs[0], (row * SLOTS + head) * HEAD_BYTES) else 2
            for page in logical:
                if status == 2 or pages[page] >= shape.pool:
                    status = 2
                    break
                base = shape.cache_offset(shape.kv_head(head), pages[page], 0)
                count = min(PAGE, visible - page * PAGE)
                if any(not _finite(body, base, count * HEAD_BYTES) for body in inputs[1:3]):
                    status = 2
                    break
        offset = j * STATE.size
        fields = STATE.unpack_from(scratch, offset)
        require(fields[34] == status and not any(fields[35:]), "D32 compact state status and padding")
        if status:
            if status == 1:
                require(0.99 <= fields[33] <= visible + 0.1, "D32 compact live state normalizer")
            else:
                require(scratch[offset:offset + 34 * 4] == bytes(34 * 4), "D32 compact invalid state payload")
        else:
            require(scratch[offset:offset + 34 * 4] == bytes(34 * 4), "D32 compact empty state payload")
        counts[status] += 1
    return dict(zip(("empty", "live", "invalid"), counts, strict=True))


def malformed(images):
    case, inputs, _ = fixture("smoke")
    shape, shift = case.shape, 4
    size = scratch_span(shape, shift)
    summary = {}
    for name, args, bases, fields, sizes in (
        ("split", inputs, BASES[:5], (*shape.scalars, shift), (size, STATE.size)),
        ("merge", (bytes(size),), BASES[4:], (shape.queries, shape.heads, shift), (shape.spans[-1], HEAD_BYTES)),
    ):
        bad = ((0, 0), (0, 33), (1, 0), (1, 2), (1, 3), (1, 5), (len(fields) - 1, 1), (len(fields) - 1, 7))
        if name == "split":
            bad += ((2, 2), (3, 0), (3, 16385), (4, 1), (4, 2049), (5, 2))
        attempts = [(fields[:i] + (value,) + fields[i + 1:], bases, 4, 16) for i, value in bad]
        attempts.extend(((fields, bases, 3, 16), (fields, bases, 4, 8)))
        for i in range(len(bases)):
            for value in (0, 1 << 36, 0x100000041, 0x1ffffffc0):
                attempts.append((fields, bases[:i] + (value,) + bases[i + 1:], 4, 16))
        for scalars, addresses, clusters, cores in attempts:
            memory = Memory(args, addresses, *sizes)
            moves, _, vectors = walk(images[name], scalars, addresses, 0, 0, memory, clusters=clusters, cores=cores)
            require(not moves and not vectors, "D32 malformed compact launch reached DMA or SIMD")
        summary[name] = len(attempts)
    return summary


def verify(build, original_build, original_proof, cases, shifts, network=None, baseline_shift=4):
    original = json.loads(original_proof.read_bytes())
    require(original["schema"] == 1 and original["source_sha256"] == old_source(), "D32 original pinned source")
    pins = {name: old_linked(original_build, name).hashes for name in OPS}
    require(pins == original["images"], "D32 original pinned images")
    images = {name: linked(build, name, ops, reuse_helper=True) for name, ops in OPS.items()}
    rows = []
    for name in cases:
        case, inputs, reference = fixture(name, network=network)
        shape = case.shape
        old, = [row for row in original["cases"] if row["case"] == name and row["shift"] == baseline_shift]
        require(tuple(old["scalars"]) == shape.scalars and tuple(old["input_sha256"]) == fingerprint(inputs)
                and old["reference_sha256"] == digest(reference), "D32 qualified original input and oracle")
        candidates = {}
        for shift in shifts:
            a, b = BASES[:5], BASES[4:]
            scratch, working = stage(images["split"], inputs, a, (*shape.scalars, shift), (scratch_span(shape, shift), STATE.size),
                                     lambda worker: schedule_split(shape, inputs, shift, a, worker))
            y, merging = stage(images["merge"], (scratch,), b, (shape.queries, shape.heads, shift), (shape.spans[-1], HEAD_BYTES),
                               lambda worker: schedule_merge(shape, shift, b, worker))
            if shift == baseline_shift:
                require(digest(expand(shape, shift, scratch)) == old["scratch_sha256"] and digest(y) == old["output_sha256"],
                        "D32 same split count changed original state or output bytes")
            candidates[shift] = dict(scratch_sha256=digest(scratch), output_sha256=digest(y), split=working, merge=merging,
                                     reference=compare_full(case, reference, y), states=check_states(shape, inputs, shift, scratch))
        rows.append(dict(case=name, scalars=shape.scalars, baseline_shift=baseline_shift, input_sha256=fingerprint(inputs),
                         reference_sha256=digest(reference), old=old, candidates=candidates))
    return dict(schema=1, source_sha256=source_digest(), original=pins, images={name: image.hashes for name, image in images.items()},
                cases=rows, rejected=malformed(images))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("build", "original_build", "original_proof"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--case", action="append", choices=CASES, required=True)
    parser.add_argument("--shift", action="append", choices=SHIFTS, type=int)
    parser.add_argument("--baseline-shift", choices=(2, 4), type=int, default=4)
    parser.add_argument("--network", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.build, args.original_build, args.original_proof, args.case, args.shift or (4, 5, 6),
                    network=args.network, baseline_shift=args.baseline_shift)
    raw = (json.dumps(report, indent=2) + "\n").encode()
    with args.out.open("xb") as file:
        file.write(raw)
    print(f"{len(report['cases'])} D32 compact cases, SHA-256 {digest(raw)}")


if __name__ == "__main__":
    main()
