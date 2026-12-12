# SPDX-License-Identifier: Apache-2.0
"""C host transfer control for a fixed-shift dataflow edge."""

import ctypes as c
from pathlib import Path
from sys import byteorder

from tensor.kl1_bridge11.contract import physical


def make_encoder(so_path):
    """Load an encoder accepting row-major FP32 bytes and a fixed bridge shape."""
    if byteorder != "little":
        raise RuntimeError("the FP32 fixture requires a little-endian host")
    control = c.CDLL(str(Path(so_path).resolve(strict=True))).k2rt_control
    control.argtypes = (c.c_void_p, c.c_void_p, *(c.c_uint,) * 5)
    control.restype = c.c_int

    def encode(raw, shape):
        if shape.shift is None:
            raise ValueError("a fixed bridge shift is required")
        minimum, size, _ = physical(shape.scalars).spans
        if type(raw) is not bytes or not minimum <= len(raw) <= shape.m * shape.stride * 4:
            raise ValueError("FP32 source extent differs from the bridge shape")
        packed = (c.c_uint8 * size)()
        status = control(c.c_char_p(raw), packed, *shape.scalars)
        if status == 2:
            raise ArithmeticError("nonfinite intermediate")
        if status:
            raise ValueError("the C encoder rejected the bridge shape")
        return bytes(packed)

    return encode
