# SPDX-License-Identifier: Apache-2.0
"""Add a bounded token-embedding extent to an existing MAIN41 mmap overlay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat


PAGE = 4096
MIB = 1 << 20
MAX_MIB = 256
MAX_EXTENTS = 256
RESERVE = 2 << 30


def identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('expected a regular source')
    return (info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino)


def parse_map(path, source, info):
    if path.stat().st_size > MIB:
        raise ValueError('existing map exceeds 1 MiB')
    lines = path.read_text(encoding='utf-8').splitlines()
    if len(lines) < 2 or lines[0] != str(source) or tuple(map(int, lines[1].split())) != info:
        raise ValueError('existing map does not bind this source')
    spans = []
    for line in lines[2:]:
        backing, local, original, length = line.rsplit(maxsplit=3)
        local, original, length = int(local), int(original), int(length)
        backing = Path(backing)
        if not backing.is_absolute() or min(local, original) < 0 or length <= 0 or any(
            value % PAGE for value in (local, original, length)
        ):
            raise ValueError('invalid existing extent')
        backing_info = identity(backing.stat())
        if backing_info[2:] == info[2:] or local + length > backing_info[0] or original + length > info[0]:
            raise ValueError('existing extent exceeds its bounded source or backing')
        spans.append((original, original + length, line))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError('existing extents overlap')
    return spans


def requested_spans(spec, head_rows, selected, available):
    if spec['name'] != 'token_embd.weight' or spec['format'] != 'BF16' or spec['shape'][0] != 2048:
        raise ValueError('expected the Qwen4Exp BF16 token embedding')
    offset, size = spec['offset'], spec['size']
    row_size = spec['shape'][0] * 2
    if len(spec['shape']) != 2 or size != spec['shape'][1] * row_size or offset < 0 or offset + size > available:
        raise ValueError('invalid token embedding dimensions or span')
    if head_rows < 0 or head_rows > MAX_MIB * MIB // row_size:
        raise ValueError('prefix row count exceeds hard limit')
    if len(selected) > MAX_MIB * MIB // row_size or any(type(row) is not int for row in selected):
        raise ValueError('invalid selected token IDs')
    ids = sorted(set(range(head_rows)).union(selected))
    if not ids or ids[0] < 0 or ids[-1] >= spec['shape'][1]:
        raise ValueError('token IDs must name existing rows')
    spans = []
    for row in ids:
        cursor = offset + row * row_size
        left = cursor // PAGE * PAGE
        right = (cursor + row_size + PAGE - 1) // PAGE * PAGE
        if right > available:
            raise ValueError('requested final page lies beyond the original file')
        if spans and left <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], right))
        else:
            spans.append((left, right))
    return ids, spans


def uncovered(requested, spans):
    for begin, end in requested:
        for first, last, _ in spans:
            if last <= begin:
                continue
            if first >= end:
                break
            if first > begin:
                yield begin, first
            begin = max(begin, last)
            if begin >= end:
                break
        if begin < end:
            yield begin, end


def chunks(stream, begin, length):
    stream.seek(begin)
    remaining = length
    while remaining:
        data = stream.read(min(remaining, 8 * MIB))
        if not data:
            raise ValueError('source shortened while reading')
        yield data
        remaining -= len(data)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def overlay(model, base_map, output, spec, head_rows, selected, max_mib):
    if not 1 <= max_mib <= MAX_MIB:
        raise ValueError('invalid overlay cap')
    if os.sysconf('SC_PAGESIZE') != PAGE:
        raise ValueError('MAIN41 overlay requires 4096-byte pages')
    model = model.resolve(strict=True)
    output = output.resolve()
    if any(character in str(model) or character in str(output) for character in ('\r', '\n', '\0')):
        raise ValueError('source and output paths must be single lines')
    if output.exists():
        raise FileExistsError(output)
    original = identity(model.stat())
    prior = parse_map(base_map, model, original) if base_map else []
    ids, requested = requested_spans(spec, head_rows, selected, original[0])
    size_requested = sum(end - start for start, end in requested)
    if size_requested > max_mib * MIB:
        raise ValueError(f'page-expanded request {size_requested} exceeds {max_mib} MiB')
    additions = list(uncovered(requested, prior))
    if len(additions) > MAX_EXTENTS:
        raise ValueError(f'request needs more than {MAX_EXTENTS} new mmap extents')
    size_added = sum(end - start for start, end in additions)
    if shutil.disk_usage(output.parent).free - size_added <= RESERVE:
        raise ValueError('overlay would reduce free disk space below 2 GiB')
    with model.open('rb') as source:
        if identity(os.fstat(source.fileno())) != original:
            raise ValueError('opened model differs from its path identity')
        pinned = hashlib.sha256()
        for data in chunks(source, spec['offset'], spec['size']):
            pinned.update(data)
        if pinned.hexdigest() != spec['sha256']:
            raise ValueError('token embedding hash does not match the pinned model tensor')
        output.mkdir(mode=0o700)
        cache = output / 'token.pages'
        records = []
        extra = []
        if additions:
            with cache.open('x+b') as backing:
                for begin, end in additions:
                    local = backing.tell()
                    expected = hashlib.sha256()
                    for data in chunks(source, begin, end - begin):
                        expected.update(data)
                        if backing.write(data) != len(data):
                            raise ValueError('short overlay write')
                    values = dict(file_offset=local, source_offset=begin, length=end-begin, sha256=expected.hexdigest())
                    records.append(values)
                    extra.append((begin, end, f'{cache} {local} {begin} {end-begin}'))
                backing.flush()
                os.fsync(backing.fileno())
                for extent in records:
                    readback = hashlib.sha256()
                    for data in chunks(backing, extent['file_offset'], extent['length']):
                        readback.update(data)
                    if readback.hexdigest() != extent['sha256']:
                        raise ValueError('overlay readback mismatch')
            cache.chmod(0o400)
        if original != identity(os.fstat(source.fileno())) or original != identity(model.stat()):
            raise ValueError('model changed while materializing overlay')
    manifest = f'{model}\n{" ".join(map(str, original))}\n' + ''.join(
        item[2] + '\n' for item in sorted(prior + extra)
    )
    receipt = dict(schema='k2rt.main42.token-overlay.v1', tensor=spec, page_bytes=PAGE, ids=len(ids),
                   ids_sha256=digest(''.join(f'{row}\n' for row in ids).encode('ascii')),
                   requested_bytes=size_requested, added_bytes=size_added, reserve_bytes=RESERVE,
                   extents=records, combined_map_sha256=digest(manifest.encode('utf-8')))
    with (output / 'receipt.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    with (output / 'map.txt').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(manifest)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--base-map', type=Path)
    parser.add_argument('--output', required=True, type=Path, help='new directory on the local NVMe')
    parser.add_argument('--head-rows', type=int, default=0)
    parser.add_argument('--ids', type=Path, help='optional JSON list of token IDs')
    parser.add_argument('--max-mib', type=int, default=MAX_MIB)
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name('token-embedding.json').read_bytes())
    selected = []
    if args.ids:
        if args.ids.stat().st_size > MIB:
            raise ValueError('IDs file exceeds 1 MiB')
        selected = json.loads(args.ids.read_bytes())
        if not isinstance(selected, list):
            raise ValueError('expected a JSON array of token IDs')
    print(json.dumps(overlay(args.model, args.base_map, args.output, spec, args.head_rows, selected, args.max_mib)))
