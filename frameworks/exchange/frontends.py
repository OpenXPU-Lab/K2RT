"""Explicit, reported CPU imports for PyTorch and ONNX Runtime."""
import ctypes as C
from dataclasses import dataclass
from sys import byteorder

_DTYPES = {1: "uint8", 2: "int8", 3: "float16", 5: "float32", 6: "int32", 7: "int64"}


@dataclass(frozen=True)
class CpuImport:
    tensor: object
    d2h_bytes: int
    shares_host_snapshot: bool
    _host_owner: object


def _admit(view, copy_to_host):
    if copy_to_host is not True:
        raise ValueError("CPU import requires copy_to_host=True. Device zero-copy is unsupported.")
    if byteorder != "little":
        raise ValueError("CPU framework import requires little-endian tensor storage")
    metadata = view.metadata()
    if metadata.dtype not in _DTYPES:
        raise ValueError("dtype is unavailable for this CPU framework import")
    return _DTYPES[metadata.dtype]


def to_torch_cpu(view, *, copy_to_host=False):
    """Download on the owner thread and wrap the snapshot as a PyTorch CPU tensor."""
    dtype_name = _admit(view, copy_to_host)
    import torch

    dtype = getattr(torch, dtype_name)
    host, metadata = view.host_snapshot()
    if not host:
        return CpuImport(torch.empty(metadata.shape, device="cpu", dtype=dtype), 0, False, host)
    tensor = torch.frombuffer(host, dtype=dtype).reshape(metadata.shape)
    shared = tensor.data_ptr() == C.addressof(C.c_ubyte.from_buffer(host))
    return CpuImport(tensor, len(host), shared, host)


def to_ort_cpu(view, *, copy_to_host=False):
    """Download on the owner thread and hand a NumPy view to CPU OrtValue."""
    dtype = _admit(view, copy_to_host)
    import numpy
    import onnxruntime

    host, metadata = view.host_snapshot()
    array = numpy.frombuffer(host, dtype=dtype).reshape(metadata.shape)
    tensor = onnxruntime.OrtValue.ortvalue_from_numpy(array, "cpu")
    shared = bool(host) and tensor.data_ptr() == array.ctypes.data
    return CpuImport(tensor, len(host), shared, array)
