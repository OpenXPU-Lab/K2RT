# SPDX-License-Identifier: Apache-2.0
"""Read original per-expert blocks from the owner's already verified, open GGUF."""
from dataclasses import dataclass
import os
from pathlib import Path
from threading import get_ident

from compiler.gguf import index
from compiler.portfolio import check, pin
from .iq_gather import Binding, _extent


class GGUFExperts:
    """Borrow a dedicated seekable cursor. The owner keeps its source immutable.

    Construct from the live model entry returned by strata_inputs, or the same
    verified file identity for an equivalent GGUF tensor directory. This checks
    the directory and descriptor. The owner supplies independent full-file and
    active-expert pins. The original gather and resident engines check the latter.
    """

    def __init__(self, stream, entry):
        check(entry.get('role') == 'model' and pin(entry['sha256']), 'trunk identity')
        self._owner = get_ident()
        self._file = stream
        self._path = Path(entry['path'])
        self._model = entry['sha256']
        self._stat = tuple(entry[k] for k in ('device', 'inode', 'bytes', 'mtime_ns'))
        check(self._path.is_absolute() and self._path.name == entry['name']
              and all(type(i) is int for i in self._stat), 'trunk path')
        self._current()
        stream.seek(0)
        header = index.parse(stream, declared_size=entry['bytes'], available=entry['bytes'])
        self._current()
        check(header.header_sha256 == entry['header_sha256'], 'trunk header')
        meta = header.fields
        arch = meta['general.architecture']
        blocks = meta[f'{arch}.block_count']
        tail = meta.get(f'{arch}.nextn_predict_layers', 0)
        active = meta[f'{arch}.expert_used_count']
        check(index.integer(blocks) and index.integer(tail, 0, blocks-1)
              and index.integer(active) and active == 8, 'Top8 trunk')
        self._shape = tuple(meta[f'{arch}.{name}'] for name in
                            ('embedding_length', 'expert_feed_forward_length', 'expert_count'))
        check(all(index.integer(x) for x in self._shape), 'expert geometry')
        self._layers = blocks-tail
        self._tensors = {t.name:t for t in header.tensors}

    def _current(self):
        check(get_ident() == self._owner and not self._path.is_symlink(), 'foreign GGUF cursor')
        for st in (os.fstat(self._file.fileno()), self._path.stat()):
            check((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) == self._stat,
                  'changed GGUF source')

    def bind(self, binding):
        """Bind each new inventory before replay, including an all-hit callback."""
        self._current()
        b = binding
        sizes = _extent(b)
        check(b.model == self._model and b.layer < self._layers, 'trunk binding')
        check((b.hidden, b.intermediate, b.experts) == self._shape, 'expert dimensions')
        check(b.formats[1] != 'IQ3_S' or b.raw_down, 'raw Down required')
        spans = []
        for name, side in (('gate', 0), ('up', 0), ('down', 1)):
            t = self._tensors.get(f'blk.{b.layer}.ffn_{name}_exps.weight')
            shape = (b.intermediate, b.hidden) if side else (b.hidden, b.intermediate)
            check(t is not None and t.dtype == b.formats[side] and t.dims == (*shape, b.experts),
                  'expert tensor')
            stride = index.extent(t.dtype, shape)
            check(stride*b.experts == t.size and stride*(1 if side else 2) == sizes[side],
                  'expert span')
            spans.append((t.offset, stride))
        return _BoundExperts(self, b, tuple(spans), frozenset(e for e, _, _ in b.inventory))


@dataclass(frozen=True)
class _BoundExperts:
    source: GGUFExperts
    binding: Binding
    spans: tuple
    selected: frozenset

    def _ranges(self, e):
        check(type(e) is int and 0 <= e < self.binding.experts and e in self.selected, 'inactive expert')
        check(get_ident() == self.source._owner, 'foreign GGUF cursor')
        return tuple((base + e*size, size) for base, size in self.spans)

    def __call__(self, e):
        stream = self.source._file

        def read(span):
            offset, size = span
            stream.seek(offset)
            data = stream.read(size)
            check(type(data) is bytes and len(data) == size, 'short expert read')
            return data

        gate, up, down = self._ranges(e)
        gu = read(gate) + read(up)
        result = gu, read(down)
        self.source._current()
        return result

    def prepare_prefetch(self, binding):
        check(binding == self.binding, 'prefetch binding')
        check(callable(getattr(os, 'posix_fadvise', None)) and hasattr(os, 'POSIX_FADV_WILLNEED'),
              'POSIX file advice unavailable')
        self.source._current()

    def prefetch(self, e):
        """Hint raw ranges only. Leave cursor position, residency and digests untouched."""
        self.source._current()
        fd = self.source._file.fileno()
        for offset, size in self._ranges(e):
            os.posix_fadvise(fd, offset, size, os.POSIX_FADV_WILLNEED)
