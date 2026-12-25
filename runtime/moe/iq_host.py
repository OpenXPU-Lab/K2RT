# SPDX-License-Identifier: Apache-2.0
"""Original packed IQ test ABI. The caller owns and authenticates the loaded library."""
import ctypes as ct
from hashlib import sha256
import struct

from compiler.kl1_iq_wsd import GRID_SHA
from compiler.lowbit.formats import FORMATS
from compiler.portfolio import check
from .dispatch import f32
from .iq_gather import _extent, replay
from .iq_native import pack, swiglu


GRID_PINS = {
    82: 'e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88',
    98: '46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d',
    110: GRID_SHA,
}


class HostProjection:
    """Synchronous, private host ABI for a single immutable binding.

    Only replay() consumes weights. The existing replay engines validate the
    complete batch and each fetched pair before invoking the two projections.
    Gate rows precede Up rows. Preserve original rank order in the final fold.
    """

    def __init__(self, binding, library, grids):
        self._sizes = _extent(binding)
        check(binding.activation in ('shared-q8-k-292', 'provider-q8-k-292'), 'Q8_K contract')
        check(binding.formats[1] != 'IQ3_S' or binding.raw_down, 'raw Down required')
        # host.cpp bounds both output widths. Both K values are then in range.
        check(binding.hidden <= 65536 and 2*binding.intermediate <= 65536, 'projection geometry')
        self._binding = binding
        self._strides = tuple(FORMATS[k].block_bytes for k in binding.formats)
        self._grids = tuple(grids.get(k) for k in self._strides)
        for stride, table in zip(self._strides, self._grids, strict=True):
            check(type(table) is bytes and sha256(table).hexdigest() == GRID_PINS[stride], 'IQ grid')
        self._row = struct.Struct(f'<{binding.hidden}f')
        self._hrow = struct.Struct(f'<{binding.intermediate}f')
        self._shared = binding.activation == 'shared-q8-k-292'
        self._library = library
        self._run = library.iq5_host_v2
        self._run.argtypes = [ct.c_uint]*5 + [ct.c_void_p, ct.c_size_t]*4
        self._run.restype = ct.c_int

    def _encode(self, x):
        return pack((self._row if len(x) == self._row.size else self._hrow).unpack(x))

    def _project(self, side, expert, raw, tags, inputs):
        b = self._binding
        m = len(tags)
        check(m in b.widths and len(inputs) == m and len(raw) == self._sizes[side], 'projection input')
        grid = self._grids[side]
        q = b''.join(inputs) if self._shared else b''.join(self._encode(x) for x in inputs)
        depth, cols, fmt = ((b.intermediate, b.hidden, self._row) if side else
                            (b.hidden, 2*b.intermediate, self._hrow))
        check(len(q) == 292*m*(depth//256), 'Q8_K bytes')
        out = ct.create_string_buffer(4*cols*m)
        rc = self._run(int(b.resident_n32), self._strides[side], m, depth, cols, raw, len(raw),
                       grid, len(grid), q, len(q), out, len(out))
        check(rc == 0, 'projection')
        values = list(fmt.iter_unpack(out.raw))
        if not side:
            values = swiglu(values[::2], values[1::2])
        return tuple((tag, fmt.pack(*v)) for tag, v in zip(tags, values, strict=True))

    def _combine(self, row, coeff, outputs):
        y = [0.0]*self._binding.hidden
        for factor, data in zip(struct.unpack('<8f', coeff), outputs, strict=True):
            y = [f32(u+f32(v*factor)) for u, v in zip(y, self._row.unpack(data), strict=True)]
        return self._row.pack(*y)

    def replay(self, batch, fetch, cache=None):
        """Replay a verified batch on the host. Optionally borrow an existing Resident."""
        run = replay if cache is None else cache.replay
        return run(self._binding, batch, fetch, self._project, self._combine,
                   encode=self._encode if self._shared else None)
