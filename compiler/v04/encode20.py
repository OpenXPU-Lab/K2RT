# SPDX-License-Identifier: Apache-2.0
"""Substitute an admitted single-row Stream16 activation encoder."""

from dataclasses import replace
from hashlib import sha256

from tensor.kl1_hpc_exact import contract as exact

from . import stream16
from .commands import Launch, check_launch


IMAGE_PIN = "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97"
_SCHEDULE = {64: 5, 192: 3}


def supports(groups):
    return type(groups) is int and groups in _SCHEDULE


def pack_spans(scalars):
    m, groups, split = scalars
    if not supports(groups) or m != 1 or split != _SCHEDULE[groups]:
        raise ValueError("exact single-row pack requires K2048 or K6144 and the reviewed schedule")
    return exact.pack_spans(scalars)


PACK = replace(exact.PACK, pointer_spans=pack_spans)


def replace_pack(old_pack, capacities):
    """Keep the caller's source, codes and status buffers and replace one launch."""
    if (not isinstance(old_pack, Launch) or old_pack.kernel != stream16.PACK
            or type(old_pack.owner) is not int or old_pack.owner not in (0, 1)):
        raise ValueError("exact single-row pack requires a Stream16 encoder on one KL1 domain")
    check_launch(old_pack, stream16.PACK, capacities)
    source, codes, metadata, groups = old_pack.arguments
    if not supports(groups):
        raise ValueError("exact single-row pack requires K2048 or K6144")
    scalars = (1, groups, _SCHEDULE[groups])
    if tuple(view.size for view in (source, codes, metadata)) != pack_spans(scalars):
        raise ValueError("exact single-row pack requires exact Stream16 encoding and status spans")
    launch = exact.lower(old_pack.owner, source, codes, metadata, scalars, capacities)
    return replace(launch, kernel=PACK)


def engines():
    return {PACK.symbol: "cl"}


def catalog(directory):
    image = (directory / "pack.bin").read_bytes()
    if sha256(image).hexdigest() != IMAGE_PIN:
        raise ValueError("unexpected exact single-row pack image")
    return {PACK.symbol: (dict(pc=0, sha256=IMAGE_PIN, payload_bytes=len(image)), image)}
