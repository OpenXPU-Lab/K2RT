# SPDX-License-Identifier: Apache-2.0
"""Use the measured two-stage SIMD encoder for canonical Stream16 single rows."""

from dataclasses import replace

from tensor.kl1_hpc_simd import lowering as split

from . import stream16
from .commands import Launch, View, check_launch


_GROUPS = frozenset((64, 192))


def supports(groups):
    return type(groups) is int and groups in _GROUPS


def scratch_bytes(groups):
    if not supports(groups):
        raise ValueError("split single-row pack requires K2048 or K6144")
    return split.scratch_bytes((1, groups))


def _check_shape(scalars):
    if len(scalars) < 2 or type(scalars[0]) is not int or scalars[0] != 1 or not supports(scalars[1]):
        raise ValueError("split single-row pack requires K2048 or K6144")


def _peak_spans(scalars):
    _check_shape(scalars)
    return split.peak_spans(scalars)


def _pack_spans(scalars):
    _check_shape(scalars)
    return split.encode_spans(scalars)


PEAK = replace(split.PEAK, pointer_spans=_peak_spans)
PACK = replace(split.ENCODE["simd"], pointer_spans=_pack_spans)


def lower_pack(pd, source, scratch, codes, metadata, shape, capacities):
    """Emit peak and SIMD launches. The caller keeps its existing completion wait."""
    _check_shape(shape)
    if len(shape) != 2 or type(pd) is not int or pd not in (0, 1):
        raise ValueError("split pack requires a single-row shape and one KL1 domain")
    _, groups = shape
    x_bytes, code_bytes, meta_bytes = stream16.pack_spans((groups,))
    views = source, scratch, codes, metadata
    needed = x_bytes, scratch_bytes(groups), code_bytes, meta_bytes
    if any(not isinstance(view, View) or type(view.owner) is not int or view.owner != pd
           or view.size != length for view, length in zip(views, needed, strict=True)):
        raise ValueError("split pack requires exact same-domain activation, scratch, code and status views")
    peak, pack = split.lower_pack(pd, *views, shape, capacities, variant="simd")
    return replace(peak, kernel=PEAK), replace(pack, kernel=PACK)


def replace_pack(old_pack, scratch, capacities):
    """Substitute both CL operations for an existing legacy encoder launch."""
    if not isinstance(old_pack, Launch) or old_pack.kernel != stream16.PACK:
        raise ValueError("split pack requires an original Stream16 encoder")
    check_launch(old_pack, stream16.PACK, capacities)
    source, codes, metadata, groups = old_pack.arguments
    return lower_pack(old_pack.owner, source, scratch, codes, metadata, (1, groups), capacities)


def engines():
    return split.engines("simd")


def catalog(directory):
    return split.catalog(directory, variant="simd")
