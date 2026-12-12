"""Read-only ordinary-buffer exchange using an already loaded K2RT core."""
import ctypes as C
from dataclasses import dataclass
from math import prod
from struct import calcsize

_U32 = C.c_uint32
_U64 = C.c_uint64
_I64 = C.c_int64
_Ptr = C.c_void_p
_Status = C.c_int32
_P = C.POINTER
_GET_HEADER = [("major", _U32), ("minor", _U32), ("bytes", _U32), ("reserved", _U32)]
_WIDTH = dict(enumerate((1, 1, 2, 2, 4, 4, 8), start=1))


class Layout(C.Structure):
    _fields_ = [("dtype", _U32), ("rank", _U32), ("reserved", _U32 * 2), ("offset", _U64),
                ("shape", _U64 * 8), ("strides", _I64 * 8)]

    @classmethod
    def of(cls, dtype, shape, strides=None, *, offset=0):
        shape = tuple(shape)
        if (type(dtype) is not int or dtype not in _WIDTH or len(shape) > 8
                or any(type(dim) is not int or not 0 <= dim < 2**64 for dim in shape)
                or type(offset) is not int or not 0 <= offset < 2**64):
            raise ValueError("invalid exchange dtype, shape or offset")
        strides = _c_strides(shape, _WIDTH[dtype]) if strides is None else tuple(strides)
        if len(strides) != len(shape) or any(type(n) is not int or not -(2**63) <= n < 2**63 for n in strides):
            raise ValueError("invalid exchange byte strides")
        return cls(dtype, len(shape), (_U32 * 2)(), offset, (_U64 * 8)(*shape), (_I64 * 8)(*strides))


class _Info(C.Structure):
    _fields_ = [("layout", Layout), ("owner", _U64), ("generation", _U64), ("stream", _U64),
                ("span_offset", _U64), ("span_bytes", _U64), ("pd", _U32), ("source", _U32)]


@dataclass(frozen=True)
class Metadata:
    dtype: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    owner: int
    generation: int
    stream: int
    span_offset: int
    span_bytes: int
    pd: int


def _call(*arguments):
    return C.CFUNCTYPE(_Status, _Ptr, *arguments)


class _BufferTable(C.Structure):
    _fields_ = _GET_HEADER + [
        ("open", _Ptr), ("alloc", _Ptr), ("retain", _call(_U64)), ("release", _call(_P(_U64))),
        ("upload", _Ptr), ("download", _call(_U64, _U64, _Ptr, _U64)), ("view", _Ptr),
        ("query", _Ptr), ("drain", _Ptr), ("close", _Ptr),
    ]


class _ExchangeTable(C.Structure):
    _fields_ = _GET_HEADER + [
        ("borrow_buffer", _call(_U64, _P(Layout), _P(_U64))), ("borrow_pool", _Ptr),
        ("retain", _call(_U64, _P(_U64))), ("info", _call(_U64, _P(_Info))),
        ("with_address", _Ptr), ("release", _call(_P(_U64))), ("stats", _Ptr),
    ]


class SdkError(RuntimeError):
    def __init__(self, operation, status):
        self.status = status
        super().__init__(f"K2RT {operation} returned {status}")


def _check(operation, status):
    if status:
        raise SdkError(operation, status)


def _table(get_api, table_type):
    get_api.argtypes = [_P(_U32), _Ptr, _P(_U32)]
    get_api.restype = _Status
    table = table_type()
    size = C.sizeof(table)
    written = _U32()
    _check("API negotiation", get_api((_U32 * 5)(1, 0, 0, 0, size), C.byref(table), C.byref(written)))
    if (written.value, table.major, table.minor, table.bytes, table.reserved) != (size, 1, 0, size, 0):
        raise SdkError("unexpected 1.0 table", -2)
    return table


def _c_strides(shape, width):
    result = []
    for dim in reversed(shape):
        result.append(width)
        width *= dim
    return tuple(reversed(result))


class Exchange:
    """Bind an existing owner and one already loaded library on the owner thread."""

    def __init__(self, core, owner):
        if type(owner) is not int or not 0 < owner < 2 ** (8 * calcsize("P")):
            raise ValueError("valid nonzero opaque K2RT context required")
        self._core = core
        self._buffers = _table(core.k2rt_buffer_get_api, _BufferTable)
        self._views = _table(core.k2rt_exchange_get_api, _ExchangeTable)
        if not all((self._buffers.retain, self._buffers.release, self._buffers.download,
                    self._views.borrow_buffer, self._views.retain, self._views.info, self._views.release)):
            raise SdkError("incomplete exchange API", -2)
        self._owner = _Ptr(owner)
        self._pending_cleanup = []

    def borrow(self, buffer_id, layout):
        if type(buffer_id) is not int or not 0 < buffer_id < 2**64 or not isinstance(layout, Layout):
            raise ValueError("invalid ordinary buffer or exchange layout")
        return self._retain(buffer_id, layout, None)

    def _retain(self, buffer_id, layout, parent):
        tensor = _TensorView(self)
        try:
            if parent is None:
                status = self._views.borrow_buffer(self._owner, buffer_id, C.byref(layout), C.byref(tensor._token))
            else:
                status = self._views.retain(self._owner, parent, C.byref(tensor._token))
            _check("tensor retain", status)
            _check("buffer retain", self._buffers.retain(self._owner, buffer_id))
            tensor._buffer.value = buffer_id
        except BaseException as exc:
            try:
                tensor.close()
            except BaseException as cleanup:
                self._pending_cleanup.append(tensor)
                raise exc from cleanup
            raise
        return tensor

    def reclaim_pending(self):
        """After the owner settles, retry only the unconsumed references."""
        while self._pending_cleanup:
            self._pending_cleanup[-1].close()
            self._pending_cleanup.pop()


class _TensorView:
    """Each consumer has its own token and reference. Close it on the owner thread."""

    def __init__(self, exchange):
        self._exchange = exchange
        self._buffer = _U64()
        self._token = _U64()

    def retain(self):
        self._require_view()
        return self._exchange._retain(self._buffer.value, None, self._token)

    def _require_view(self):
        if not self._token.value:
            raise ValueError("tensor exchange token is closed")

    def metadata(self):
        self._require_view()
        info = _Info()
        exchange = self._exchange
        _check("tensor metadata", exchange._views.info(exchange._owner, self._token, C.byref(info)))
        layout = info.layout
        if (layout.rank > 8 or layout.dtype not in _WIDTH or info.source != 1
                or info.owner != exchange._owner.value):
            raise SdkError("invalid ordinary-buffer exchange metadata", -1)
        return Metadata(layout.dtype, tuple(layout.shape[:layout.rank]), tuple(layout.strides[:layout.rank]),
                        layout.offset, info.owner, info.generation, info.stream,
                        info.span_offset, info.span_bytes, info.pd)

    def host_snapshot(self):
        """Explicit synchronous D2H for a canonically contiguous layout."""
        metadata = self.metadata()
        width = _WIDTH[metadata.dtype]
        size = prod(metadata.shape) * width
        if not size:
            return bytearray(), metadata
        if metadata.strides != _c_strides(metadata.shape, width):
            raise ValueError("CPU framework snapshot requires a C-contiguous exchange view")
        if (size, metadata.offset) != (metadata.span_bytes, metadata.span_offset):
            raise SdkError("dense layout and backing span disagree", -1)
        host = bytearray(size)
        address = (C.c_ubyte * size).from_buffer(host)
        exchange = self._exchange
        _check("explicit D2H", exchange._buffers.download(exchange._owner, self._buffer,
                                                          metadata.span_offset, address, size))
        return host, metadata

    def close(self):
        exchange = self._exchange
        if self._token.value:
            status = exchange._views.release(exchange._owner, C.byref(self._token))
            if status:
                if not self._token.value and self._buffer.value:
                    try:
                        _check("buffer release", exchange._buffers.release(exchange._owner, C.byref(self._buffer)))
                    except SdkError as secondary:
                        raise SdkError("tensor release", status) from secondary
                raise SdkError("tensor release", status)
        if self._buffer.value:
            _check("buffer release", exchange._buffers.release(exchange._owner, C.byref(self._buffer)))

    def __enter__(self):
        self._require_view()
        return self

    def __exit__(self, *_):
        self.close()
