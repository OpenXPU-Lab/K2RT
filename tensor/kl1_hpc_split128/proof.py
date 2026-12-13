# SPDX-License-Identifier: Apache-2.0
"""Verify linked D128 instructions and replay both whole device graphs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from

from tensor.kl1_hpc_split.contract import page_range
from tensor.kl1_hpc_split.proof import BASES, Memory, linked, merge_schedule, split_schedule, walk
from tensor.kl1_paged13.contract import PAGE, SLOTS, fingerprint, validate_addresses

from .contract import CASES, DIAGNOSTIC, HEAD_BYTES, STATE, TILE, compare, fixture, read_meta, require, scratch_span, splits_for


STAGES = ("base", "split", "merge")


def digest(payload):
    return sha256(payload).hexdigest()


def source_digest():
    return digest(Path(__file__).with_name("wide.xpu").read_bytes())


def stage(images, name, fields, bases, memory, schedule):
    operations = transfers = 0
    for lane in range(16):
        for cluster in range(4):
            events, steps = walk(images[name], fields, bases, cluster, lane, memory)
            require(events == list(schedule(4 * lane + cluster)), f"D128 {name} unexpected linked DMA schedule")
            operations += steps
            transfers += len(events)
    require(len(memory.writers) * memory.store_span == len(memory.output), f"D128 {name} incomplete output coverage")
    return dict(dma=transfers, machine_steps=operations, writes=len(memory.writers))


def replay(images, shape, inputs, shift):
    base_bases, split_bases, merge_bases = (*BASES[:4], BASES[-1]), BASES[:5], BASES[4:]
    validate_addresses(shape, base_bases)
    size = scratch_span(shape, shift)
    base = Memory(inputs, base_bases, shape.spans[-1], HEAD_BYTES)
    partial = Memory(inputs, split_bases, size, STATE.size)
    merge = Memory((partial.output,), merge_bases, shape.spans[-1], HEAD_BYTES)
    counts = {
        "base": stage(images, "base", shape.scalars, base_bases, base,
                      lambda worker: split_schedule(shape, inputs, 0, base_bases, worker,
                                                    head_bytes=HEAD_BYTES, tile=TILE, state_bytes=HEAD_BYTES)),
        "split": stage(images, "split", (*shape.scalars, shift), split_bases, partial,
                       lambda worker: split_schedule(shape, inputs, shift, split_bases, worker,
                                                     head_bytes=HEAD_BYTES, tile=TILE, state_bytes=STATE.size)),
        "merge": stage(images, "merge", (shape.queries, shape.heads, shift), merge_bases, merge,
                       lambda worker: merge_schedule(shape, shift, merge_bases, worker,
                                                     head_bytes=HEAD_BYTES, state_bytes=STATE.size)),
    }
    return bytes(base.output), bytes(merge.output), bytes(partial.output), counts


def inspect_scratch(shape, shift, inputs, scratch):
    require(len(scratch) == scratch_span(shape, shift), "D128 scratch byte extent")
    lengths, pages = read_meta(shape, inputs)
    splits = splits_for(shift)
    counts = [0, 0, 0]

    def valid_words(payload, offset):
        return all(word & 0x7fffffff <= 0x41800000 for word in unpack_from("<128I", payload, offset))

    for offset in range(0, len(scratch), STATE.size):
        head_job, split = divmod(offset // STATE.size, splits)
        row, head = divmod(head_job, SLOTS)
        visible = lengths[row]
        wanted = 0
        if head < shape.heads and visible > shape.context:
            wanted = 2
        elif head < shape.heads and (logical := page_range(visible, split, splits)):
            valid = valid_words(inputs[0], head_job * HEAD_BYTES)
            for page in logical:
                if not valid or pages[page] >= shape.pool:
                    valid = False
                    break
                start = shape.cache_offset(shape.kv_head(head), pages[page], 0)
                count = min(PAGE, visible - page * PAGE)
                if any(not valid_words(payload, start + token * HEAD_BYTES)
                       for payload in inputs[1:3] for token in range(count)):
                    valid = False
                    break
            wanted = 1 if valid else 2
        fields = STATE.unpack_from(scratch, offset)
        require(fields[130] == wanted and not any(fields[131:]), "D128 scratch status or padding")
        if wanted == 1:
            require(0.99 <= fields[129] <= visible + 0.1, "D128 local normalizer outside admissible interval")
        else:
            require(scratch[offset:offset + 130 * 4] == bytes(130 * 4), "D128 inactive state not cleared")
        counts[wanted] += 1
    return dict(zip(("empty", "live", "invalid"), counts, strict=True))


def reject_invalid(images):
    shape, _, inputs, _ = fixture("diag")
    base_bases, split_bases, merge_bases = (*BASES[:4], BASES[-1]), BASES[:5], BASES[4:]
    output = shape.spans[-1]
    scratch = scratch_span(shape, 2)
    invalid = {}
    for name, bases, fields, payloads, span, width in (
        ("base", base_bases, shape.scalars, inputs, output, HEAD_BYTES),
        ("split", split_bases, (*shape.scalars, 2), inputs, scratch, STATE.size),
        ("merge", merge_bases, (shape.queries, shape.heads, 2), (bytes(scratch),), output, HEAD_BYTES),
    ):
        errors = [(0, 0), (0, 33), (1, 0), (1, 5)]
        if name != "merge":
            errors.extend(((2, 3), (3, 0), (3, 4097), (4, 1), (4, 513), (5, 2)))
        if name != "base":
            errors.append((len(fields) - 1, 4))
        attempts = [(fields[:i] + (bad,) + fields[i + 1:], bases, 4, 16) for i, bad in errors]
        attempts.extend(((fields, bases, 1, 16), (fields, bases, 4, 8)))
        for i in range(len(bases)):
            for bad in (0, 0x101000044, 0x2ffffffc0, 0x10000000100):
                attempts.append((fields, bases[:i] + (bad,) + bases[i + 1:], 4, 16))
        for params, addresses, clusters, cores in attempts:
            memory = Memory(payloads, addresses, span, width)
            events, _ = walk(images[name], params, addresses, 0, 0, memory, clusters=clusters, cores=cores)
            require(not events, f"D128 {name} malformed launch touched GM")
        invalid[name] = len(attempts)
    return invalid


def verify(build, names, shifts, captures):
    images = {name: linked(build, name) for name in STAGES}
    rejection = reject_invalid(images)
    records = []
    for name in names:
        shape, lengths, inputs, expected = fixture(name, captures)
        for shift in shifts:
            base, candidate, scratch, stats = replay(images, shape, inputs, shift)
            records.append(dict(case=name, shift=shift, shape=shape.scalars, visible=lengths,
                                input_sha256=fingerprint(inputs), reference_sha256=digest(expected),
                                base_sha256=digest(base), output_sha256=digest(candidate), scratch_sha256=digest(scratch),
                                reference=dict(base=compare(shape, expected, base), split=compare(shape, expected, candidate)),
                                states=inspect_scratch(shape, shift, inputs, scratch), stages=stats))
    return dict(schema=1, source_sha256=source_digest(), rejected=rejection,
                images={name: image.hashes for name, image in images.items()}, cases=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--shift", type=int, choices=range(4), action="append")
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    proof = verify(args.build, args.case or DIAGNOSTIC, args.shift or (2,), args.captures)
    encoded = json.dumps(proof, indent=2) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(encoded)
        print(f"{len(proof['cases'])} D128 linked cases, SHA-256 {digest(encoded.encode('utf-8'))}")


if __name__ == "__main__":
    main()
