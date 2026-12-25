# SPDX-License-Identifier: Apache-2.0
"""Replay compact D128 scratch and bounded two-pass merge from linked words."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
from struct import unpack_from

from tensor.kl1_hpc_split.contract import page_range
from tensor.kl1_flow9.proof import normalize_listing
from tensor.kl1_hpc_split.proof import BASES, Linked, Memory, _finite, instructions, linked, split_schedule, walk
from tensor.kl1_hpc_split128.contract import (CASES, DIAGNOSTIC, HEAD_BYTES, PAGE, SLOTS, STATE, TILE, compare,
                                            fixture, read_meta, require)
from tensor.kl1_hpc_split128.proof import digest, stage
from tensor.kl1_isa8.admission import admit_linked, decode
from tensor.kl1_paged13.contract import LINE_WORDS, MAX_QUERY, fingerprint, validate_addresses

from .contract import BATCH, SHIFTS, STAGES, inspect_scratch, scratch_span, source_digest, splits_for


def linked_many(build, name):
    if name != "merge":
        return linked(build, name)
    a, b = build / "a", build / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "two independent merge build directories")
    artifacts = []
    for directory in (a, b):
        payload = {ext: (directory / f"merge.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm", "sections")}
        banner = f"/{directory.name}/merge.elf:\tfile format ELF32-xpu".encode("ascii")
        for ext in ("asm", "sections"):
            payload[ext] = normalize_listing(payload[ext].replace(banner, b"/block.elf:\tfile format ELF32-xpu", 1))
        artifacts.append(payload)
    require(artifacts[0] == artifacts[1], "many-split merge double build bytes")
    artifacts = artifacts[0]
    raw, asm = artifacts["bin"], artifacts["asm"].decode("ascii")
    identity = admit_linked(artifacts["elf"], asm, image=raw, engine="cl")
    rows = decode(raw, asm, section="KERNEL")
    entry = int(rows[0]["operands"].partition("<")[0].strip(), 0)
    frame = -int(rows[entry + 8]["operands"].split(",")[-1], 0)
    require(0 < frame <= 16384 and frame % 64 == 0, "bounded merge frame")
    calls = [pc for pc, row in rows.items() if row["op"] == "jal"]
    require(len(calls) == 3, "expected three sites calling one arithmetic helper")
    target = int(rows[calls[0]]["operands"].partition("<")[0].strip(), 0)
    code = instructions({pc: row for pc, row in rows.items() if pc not in calls[1:]}, entry, frame, len(raw))
    for pc in calls[1:]:
        row = rows[pc]
        immediate = int(row["operands"].partition("<")[0].strip(), 0)
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(entry < pc < target and immediate == target and word == 0xf8000000 | target,
                "all bounded merge helper calls must enter the same checked routine")
        code[pc] = "jal", (str(immediate),)
    require(len(code) == identity.decoded_words, "unreviewed merge word")
    return Linked(code, entry, frame, {**{k: digest(v) for k, v in artifacts.items()}, "words": identity.decoded_words,
                                       "entry": entry, "stack_bytes": frame, "image_bytes": len(raw)})


def schedule_split(shape, inputs, shift, bases, worker):
    lengths, pages = read_meta(shape, inputs)
    splits = splits_for(shift)
    q, k, v, meta, scratch = bases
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
                for offset in range(0, count, TILE):
                    tokens = min(TILE, count - offset)
                    start = shape.cache_offset(shape.kv_head(head), physical, offset)
                    bytes_used = tokens * HEAD_BYTES
                    yield "l_gm2lm", k + start, bytes_used
                    yield "l_gm2lm", v + start, bytes_used
                    good = all(_finite(payload, start + token * HEAD_BYTES, HEAD_BYTES)
                               for payload in inputs[1:3] for token in range(tokens))
                    if not good:
                        break
        yield "s_lm2gm", scratch + job * STATE.size, STATE.size


def schedule_merge(shape, shift, bases, scratch_blob, worker):
    splits = splits_for(shift)
    scratch, y = bases
    batch_bytes = BATCH * STATE.size
    for head_job in range(worker, shape.queries * SLOTS, 64):
        query, head = divmod(head_job, SLOTS)
        if head < shape.heads:
            start = (query * shape.heads + head) * splits * STATE.size
            offsets = range(start, start + splits * STATE.size, batch_bytes)
            active, invalid = False, False
            for offset in offsets:
                yield "l_gm2lm", scratch + offset, batch_bytes
                statuses = [unpack_from("<I", scratch_blob, offset + i * STATE.size + 520)[0] for i in range(BATCH)]
                if any(value > 1 for value in statuses):
                    invalid = True
                    break
                active |= 1 in statuses
            if active and not invalid and splits > BATCH:
                for offset in offsets:
                    yield "l_gm2lm", scratch + offset, batch_bytes
        yield "s_lm2gm", y + head_job * HEAD_BYTES, HEAD_BYTES


def baseline(image, shape, inputs):
    bases = (*BASES[:4], BASES[-1])
    validate_addresses(shape, bases)
    memory = Memory(inputs, bases, shape.spans[-1], HEAD_BYTES)
    moves = partial(split_schedule, shape, inputs, 0, bases, head_bytes=HEAD_BYTES, tile=TILE, state_bytes=HEAD_BYTES)
    counts = stage({"base": image}, "base", shape.scalars, bases, memory, moves)
    return bytes(memory.output), counts


def candidate(images, shape, inputs, shift):
    split_bases, merge_bases = BASES[:5], BASES[4:]
    split = Memory(inputs, split_bases, scratch_span(shape, shift), STATE.size)
    merge = Memory((split.output,), merge_bases, shape.spans[-1], HEAD_BYTES)
    scopes = (("split", (*shape.scalars, shift), split_bases, split, partial(schedule_split, shape, inputs, shift, split_bases)),
              ("merge", (shape.queries, shape.heads, shift), merge_bases, merge,
               partial(schedule_merge, shape, shift, merge_bases, split.output)))
    counts = {name: stage(images, name, fields, bases, memory, moves) for name, fields, bases, memory, moves in scopes}
    return bytes(merge.output), bytes(split.output), counts


def reject_invalid(images):
    shape, _, inputs, _ = fixture("diag")
    invalid = {}
    for name, bases, fields, payloads, span, width in (
        ("split", BASES[:5], (*shape.scalars, 4), inputs, scratch_span(shape, 4), STATE.size),
        ("merge", BASES[4:], (shape.queries, shape.heads, 4), (bytes(scratch_span(shape, 4)),), shape.spans[-1], HEAD_BYTES),
    ):
        errors = [(0, 0), (0, 33), (1, 0), (1, 2), (1, 5), (len(fields) - 1, 2), (len(fields) - 1, 7)]
        if name == "split":
            errors.extend(((2, 3), (3, 0), (3, 4097), (4, 1), (4, 513), (5, 2)))
        attempts = [(fields[:i] + (bad,) + fields[i + 1:], bases, 4, 16) for i, bad in errors]
        attempts.extend(((fields, bases, 1, 16), (fields, bases, 4, 8)))
        for i in range(len(bases)):
            for bad in (0, 0x101000044, 0x2ffffffc0, 0x10000000100):
                attempts.append((fields, bases[:i] + (bad,) + bases[i + 1:], 4, 16))
        for scalars, addresses, clusters, cores in attempts:
            memory = Memory(payloads, addresses, span, width)
            events, _ = walk(images[name], scalars, addresses, 0, 0, memory, clusters=clusters, cores=cores)
            require(not events, f"D128 compact {name} malformed launch issued DMA")
        invalid[name] = len(attempts)
    return invalid


def verify(build, original_build, cases, shifts, captures):
    original = linked(original_build, "base")
    images = {name: linked_many(build, name) for name in STAGES}
    rejection = reject_invalid(images)
    records = []
    for name in cases:
        shape, lengths, inputs, expected = fixture(name, captures)
        control, control_counts = baseline(original, shape, inputs)
        base_metrics = compare(shape, expected, control)
        for shift in shifts:
            output, scratch, counts = candidate(images, shape, inputs, shift)
            records.append(dict(case=name, shift=shift, shape=shape.scalars, visible=lengths,
                                input_sha256=fingerprint(inputs), reference_sha256=digest(expected),
                                base_sha256=digest(control), output_sha256=digest(output), scratch_sha256=digest(scratch),
                                reference=dict(base=base_metrics, split=compare(shape, expected, output)),
                                states=inspect_scratch(shape, shift, inputs, scratch), stages={"base": control_counts, **counts}))
    return dict(schema=1, source_sha256=source_digest(), rejected=rejection, baseline=original.hashes,
                images={name: image.hashes for name, image in images.items()}, cases=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("original_build", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--shift", type=int, choices=SHIFTS, action="append")
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify(args.build, args.original_build, args.case or DIAGNOSTIC, args.shift or (4,), args.captures)
    encoded = json.dumps(report, indent=2) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(encoded)
        print(f"{len(report['cases'])} many-split linked cases, SHA-256 {digest(encoded.encode('utf-8'))}")


if __name__ == "__main__":
    main()
