# SPDX-License-Identifier: Apache-2.0
"""Typed arguments for the existing IQ4_XS chain-pool projection provider."""
import dense46

SYMBOLS = dict(f32="k2rt46_f32_q8k_pad320", activation="k2rt45_iq4_activation",
               probe="k2rt45_iq4_probe", fold="k2rt45_iq4_fold",
               d46ba=dense46.SYMBOLS["d46ba"])
FRONT = tuple(SYMBOLS)
BACK = FRONT[:4]
WEIGHTS = ("w0","s0","d0","baw","w1","s1","d1")
SIZES = {key: dense46.SIZES[key] for key in ("x","qkvz","ba","baw","mid","y")}


def _section(i, k, n, src, dst):
    sizes = dict(w=k*n, s=k*n//32, d=k*n//64, code=k//256*320,
                 code_status=k//256*64, q=k*32, gain=64, p=k*n//8)
    SIZES.update({name+i: size for name, size in sizes.items()})
    return ((src, "code"+i, "code_status"+i, k),
            ("code"+i, "q"+i, "gain"+i, k),
            ("p"+i, "w"+i, "q"+i, k, n),
            ("p"+i, "s"+i, "d"+i, "gain"+i, dst, k, n))


ARGS = (*_section("0", 2048, 12288, "x", "qkvz"), dense46.ARGS["d46ba"],
        *_section("1", 4096, 2048, "mid", "y"))


def _op(role, keys, views, caps, pd):
    from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch
    def extent(actual):
        if actual != tuple(k for k in keys if type(k) is int):
            raise ValueError("IQ4_XS projection shape")
        return tuple(SIZES[k] for k in keys if isinstance(k, str))
    sd = role == "probe"
    kernel = Kernel(Signature("gdn_iq4", (), (role,)), SYMBOLS[role],
                    tuple(U32 if type(k) is int else BUFFER for k in keys),
                    4, 8 if sd else 16, frozenset({"kl1.sdnn" if sd else "kl1.cl"}),
                    extent, pointer_alignment=256)
    op = Launch(pd, kernel, tuple(k if type(k) is int else views[k] for k in keys))
    check_launch(op, kernel, caps)
    return op


def front(views, caps, pd=0):
    return tuple(_op(role, keys, views, caps, pd) for role, keys in zip(FRONT, ARGS[:5]))


def back(views, caps, pd=0):
    return tuple(_op(role, keys, views, caps, pd) for role, keys in zip(BACK, ARGS[5:]))
