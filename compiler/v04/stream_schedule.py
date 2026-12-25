# SPDX-License-Identifier: Apache-2.0
"""Plan borrowed KL1 stream resources before the owner acquires the device.

One instance describes a compiled graph variant. An execution may bind
fewer programs than its limit when a sparse row group never occurs. All
reservations include that path. Nothing here opens another runtime.
"""
from dataclasses import dataclass


def _uint(value, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError("expected an unsigned integer")
    return value


def _pair(values):
    if type(values) not in (tuple, list) or len(values) != 2:
        raise ValueError("expected a PD0/PD1 pair")
    return tuple(_uint(x) for x in values)


@dataclass(frozen=True)
class Inventory:
    programs: tuple[int, int]
    bytes: tuple[int, int]

    def __post_init__(self):
        for field in ("programs", "bytes"):
            object.__setattr__(self, field, _pair(getattr(self, field)))

    def reserve(self, initial, *, lazy=(0, 0), observed=(0, 0), cap=64):
        """Reject partial admission before either domain starts."""
        limit = _uint(cap, positive=True)
        total = tuple(a + b for a, b in zip(initial.programs, _pair(lazy)))
        memory = tuple(max(a, b) for a, b in zip(initial.bytes, _pair(observed)))
        if any(n > min(limit, free) for n, free in zip(total, self.programs)):
            raise ValueError("program handle limit")
        if any(n > free for n, free in zip(memory, self.bytes)):
            raise ValueError("HBM inventory")
        return Inventory(total, memory)


@dataclass(frozen=True)
class PanelBatch:
    query_offset: int
    rows: int
    panel_offset: int
    panels: int
    retained: int


def attention_batches(rows, keys, *, tile_rows, tile_keys, max_batch, reuse):
    """Lower exact per-tile key counts. A retained query never crosses a batch."""
    for x in (rows, tile_rows, tile_keys, max_batch):
        _uint(x, positive=True)
    if type(reuse) is not bool or len(keys) != (rows + tile_rows - 1)//tile_rows:
        raise ValueError("invalid tile count or reuse flag")
    batches = []
    for t, count in enumerate(keys):
        n = (_uint(count, positive=True) + tile_keys - 1)//tile_keys
        first = t * tile_rows
        for k in range(0, n, max_batch):
            width = min(n-k, max_batch)
            batches.append(PanelBatch(first, min(rows-first, tile_rows), k, width,
                                      width-1 if reuse else 0))
    return tuple(batches)


def grouped_launches(rows, slots, full_row, savings):
    """Per domain dynamic row grouping. 'savings' holds (width,count,saved)."""
    _uint(rows)
    _uint(slots, positive=True)
    _uint(full_row, positive=True)
    used = saved = 0
    seen = set()
    for width, count, delta in savings:
        _uint(width, positive=True)
        _uint(count)
        _uint(delta)
        if width in seen or delta >= full_row*width:
            raise ValueError("invalid grouping model")
        used += width*count
        saved += delta*count
        seen.add(width)
    if used > rows*slots:
        raise ValueError("routed slots exceed the row budget")
    return rows*full_row-saved
