"""Read-only GGUF tensor mapping for the portable CPU model examples."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import prod
import mmap
from pathlib import Path
import struct

import numpy as np


SCALARS = {
    0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?',
    10: 'Q', 11: 'q', 12: 'd',
}
DENSE_DTYPES = {0: '<f4', 1: '<f2', 30: '<u2'}
Q8_0 = 8


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ArrayCount:
    item_type: int
    count: int
    offset: int


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int


class _Reader:
    def __init__(self, storage: mmap.mmap):
        self.storage = storage
        self.pos = 0

    def skip(self, size: int) -> int:
        start = self.pos
        self.pos += size
        if self.pos > len(self.storage):
            raise ValueError('truncated GGUF')
        return start

    def unpack(self, layout: str):
        layout = struct.Struct('<' + layout)
        values = layout.unpack_from(self.storage, self.skip(layout.size))
        return values[0] if len(values) == 1 else values

    def string(self, materialize: bool = True):
        size = self.unpack('Q')
        start = self.skip(size)
        if materialize:
            return self.storage[start:self.pos].decode('utf-8')
        return None

    def value(self, tag: int):
        if tag in SCALARS:
            return self.unpack(SCALARS[tag])
        if tag == 8:
            return self.string()
        if tag != 9:
            raise ValueError(f'unknown GGUF metadata type {tag}')
        item_tag, count = self.unpack('IQ')
        offset = self.pos
        if item_tag in SCALARS:
            self.skip(count * struct.calcsize('<' + SCALARS[item_tag]))
        elif item_tag == 8:
            if count > (len(self.storage) - self.pos) // 8:
                raise ValueError('truncated GGUF string array')
            for _ in range(count):
                self.string(materialize=False)
        else:
            raise ValueError(f'unsupported GGUF metadata array item type {item_tag}')
        return ArrayCount(item_tag, count, offset)


class GGUF:
    """Maps each supported storage format without eagerly expanding model weights."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with self.path.open('rb') as stream:
            self.storage = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._index()
        except BaseException:
            self.storage.close()
            raise

    def _index(self):
        reader = _Reader(self.storage)
        if reader.unpack('4s') != b'GGUF':
            raise ValueError('expected little-endian GGUF magic')
        version, tensor_count, metadata_count = reader.unpack('IQQ')
        if version not in (2, 3):
            raise ValueError(f'unsupported GGUF version {version}')
        self.version = version
        self.metadata = {}
        for _ in range(metadata_count):
            key = reader.string()
            if key in self.metadata:
                raise ValueError(f'duplicate GGUF metadata key {key}')
            self.metadata[key] = reader.value(reader.unpack('I'))
        alignment = self.metadata.get('general.alignment', 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError('invalid GGUF alignment')
        entries = {}
        for _ in range(tensor_count):
            name = reader.string()
            rank = reader.unpack('I')
            if not 1 <= rank <= 4:
                raise ValueError(f'invalid tensor rank for {name}')
            shape = tuple(reader.unpack('Q') for _ in range(rank))[::-1]
            kind, relative = reader.unpack('IQ')
            if name in entries or not all(shape) or relative % alignment:
                raise ValueError(f'invalid GGUF tensor entry {name}')
            if kind == Q8_0:
                if shape[-1] % 32:
                    raise ValueError(f'unaligned Q8_0 tensor {name}')
                size = prod(shape) // 32 * 34
            elif kind in DENSE_DTYPES:
                size = prod(shape) * np.dtype(DENSE_DTYPES[kind]).itemsize
            else:
                raise ValueError(f'unsupported GGML type {kind} for {name}')
            entries[name] = (shape, kind, relative, size)
        self.data_offset = (reader.pos + alignment - 1) // alignment * alignment
        self.tensors = {}
        minimum = self.data_offset
        for name, (shape, kind, relative, size) in sorted(entries.items(), key=lambda item: item[1][2]):
            offset = self.data_offset + relative
            if offset < minimum or offset + size > len(self.storage):
                raise ValueError(f'overlapping or truncated GGUF tensor {name}')
            self.tensors[name] = TensorInfo(name, shape, kind, offset, size)
            minimum = offset + size

    def tensor(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        if info.ggml_type == Q8_0:
            shape = (*info.shape[:-1], info.shape[-1] // 32, 34)
            return np.ndarray(shape, dtype='u1', buffer=self.storage, offset=info.offset)
        result = np.ndarray(info.shape, dtype=DENSE_DTYPES[info.ggml_type],
                            buffer=self.storage, offset=info.offset)
        if info.ggml_type == 30:
            return (result.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return result

    def matching_token_ids(self, names: set[bytes]) -> tuple[int, ...]:
        tokens = self.metadata.get('tokenizer.ggml.tokens')
        if not isinstance(tokens, ArrayCount) or tokens.item_type != 8:
            return ()
        reader = _Reader(self.storage)
        reader.pos = tokens.offset
        lengths = {len(name) for name in names}
        ids = []
        for index in range(tokens.count):
            size = reader.unpack('Q')
            start = reader.skip(size)
            if size in lengths and self.storage[start:reader.pos] in names:
                ids.append(index)
        return tuple(ids)
