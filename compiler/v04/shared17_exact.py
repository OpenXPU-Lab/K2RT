# SPDX-License-Identifier: Apache-2.0
"""Ordered FP32 projection across the resident Stream16 W8/FP16 buffers."""

from dataclasses import replace
from hashlib import sha256

from .commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps


IMAGE_PINS = dict(decode="645057b2f7eeae407ecfccc918efbe9fee3783aa5f0edfdd61683a97aa788183",
                  prefill="71dced10e58739a7bdc93d040915993415e6434121c52c54974e43fec2c46fd5")


def spans(args, decode):
    n, k, rows, pitch = args
    if (not 32 <= n <= 65536 or not 128 <= k <= 6144 or not 1 <= rows <= 32 or (rows == 1) != decode
            or not n <= pitch <= 262144 or n % 32 or k % 128 or pitch % 32):
        raise ValueError("ordered shared SIMD projection shape or stride")
    return n*k, n*k//16, rows*k*4, ((rows-1)*pitch+n)*4


KERNELS = tuple(Kernel(Signature("shared17_exact_" + phase, ("i8", "f16", "f32", "f32"), ("n32-k32", "row")),
                       "k2rt_shared17_exact_" + phase, (BUFFER,)*4 + (U32,)*4, 4, 16,
                       frozenset({"kl1.cl4.core16"}), lambda args, single=phase == "decode": spans(args, single))
                for phase in ("decode", "prefill"))


def bind(command, constant, column, projection, layout, capacities):
    arena, _, _, _, immutable, _ = layout
    _, source, target, _, k, rows, pitch = command.arguments
    n = constant.n
    encoded = projection.projection.commands[-1].arguments[1:3]
    storage = immutable[constant]

    def relocated(view):
        region = projection.region(view)
        return arena.view(storage[region] + view.offset-projection.regions[region].start, view.size)

    codes, scales = map(relocated, encoded)
    size = ((rows-1)*pitch+n)*4
    if column < 0 or column*4 + size > target.size:
        raise ValueError("ordered shared SIMD projection crosses the old output view")
    output = replace(target, offset=target.offset+column*4, size=size)
    kernel = KERNELS[rows != 1]
    kernel_args = (n, k, rows, pitch)
    views = (codes, scales, source, output)
    if tuple(view.size for view in views) != spans(kernel_args, rows == 1) or any(
            overlaps(a, b) for i, a in enumerate(views) for b in views[i+1:]):
        raise ValueError("ordered shared SIMD projection views")
    launch = Launch(command.owner, kernel, (*views, *kernel_args))
    check_launch(launch, kernel, capacities)
    return launch


def catalog(directory):
    result = {}
    for phase, kernel in zip(("decode", "prefill"), KERNELS, strict=True):
        raw = (directory / f"{phase}.bin").read_bytes()
        identity = IMAGE_PINS[phase]
        if sha256(raw).hexdigest() != identity:
            raise ValueError("unexpected ordered shared SIMD " + phase + " image")
        result[kernel.symbol] = dict(pc=0, sha256=identity, payload_bytes=len(raw)), raw
    return result
