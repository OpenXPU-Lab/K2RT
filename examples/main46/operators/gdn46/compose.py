# SPDX-License-Identifier: Apache-2.0
"""Construct a resident GDN step from two K2RT adapters. No runtime or fence."""
from compiler.v04.commands import View, check_view


def sizes(projection, middle):
    """Map external view names to byte lengths. qkv and z alias qkvz."""
    result = projection.SIZES.copy()
    for name, length in middle.SIZES.items():
        if name not in ("qkv", "z") and result.setdefault(name, length) != length:
            raise ValueError("GDN interface mismatch " + name)
    if middle.SIZES["qkv"] + middle.SIZES["z"] != result["qkvz"]:
        raise ValueError("GDN QKVZ partition")
    return result


def step(projection, middle, views, caps, pd=0):
    """Use disjoint views for old and new history/state. Caller controls publication."""
    spans = []
    for name, length in sizes(projection, middle).items():
        v = views.get(name)
        if not isinstance(v, View) or v.owner != pd or v.size != length:
            raise ValueError("invalid GDN view " + name)
        if any(type(x) is not int for x in (v.owner, v.allocation, v.offset, v.size)):
            raise ValueError("noninteger GDN view " + name)
        check_view(v, caps, alignment=256)
        spans.append((v.allocation, v.offset, v.offset + length, name))
    spans.sort()
    for a, b in zip(spans, spans[1:]):
        if a[0] == b[0] and a[2] > b[1]:
            raise ValueError("GDN alias " + a[3] + " " + b[3])
    src = views["qkvz"]
    qkv = View(pd, src.allocation, src.offset, middle.SIZES["qkv"])
    z = View(pd, src.allocation, src.offset + qkv.size, middle.SIZES["z"])
    inner = {k: views[k] for k in middle.SIZES if k not in ("qkv", "z")}
    inner.update(qkv=qkv, z=z)
    return (*projection.front(views, caps, pd), *middle.middle(inner, caps, pd),
            *projection.back(views, caps, pd))
