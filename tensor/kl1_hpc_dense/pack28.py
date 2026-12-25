# SPDX-License-Identifier: Apache-2.0
"""Exact M28 activation pack for the existing dense product layout."""

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps

from .contract import pack_spans as dense_spans


TOKENS = 28
GROUPS = (64, 192)


def pack_spans(args):
    groups, = args
    if type(groups) is not int or groups not in GROUPS:
        raise ValueError("dense M28 pack requires K=2048 or K=6144")
    return dense_spans((TOKENS, groups))


PACK = Kernel(Signature("hpc_dense_pack28", ("f32", "a8", "i32"), ("token-k", "k32-row128", "token-k1024")),
              "k2rt_hpc_dense_pack28", (BUFFER,) * 3 + (U32,), 4, 16,
              frozenset({"kl1.cl4.core16"}), pack_spans)


def lower(pd, source, codes, metadata, groups, capacities):
    if overlaps(source, codes) or overlaps(source, metadata) or overlaps(codes, metadata):
        raise ValueError("dense M28 activation pack requires disjoint storage")
    launch = Launch(pd, PACK, (source, codes, metadata, groups))
    check_launch(launch, PACK, capacities)
    return launch
