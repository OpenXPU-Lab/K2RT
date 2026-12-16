# SPDX-License-Identifier: Apache-2.0
"""Opt-in MAIN46 W13/EW Q4_K output contract for a resident GDN layer."""
import plan
import w5

KEYS = dict(x="mid", q="bq4", sums="bsums4", gain="bgain4",
            low="blow4", meta="bmeta4", y="y")
SIZES = dict(x=16384, q=17408, sums=16384, gain=64, low=4194304, meta=1179648, y=8192)
NAMES = ("k2rt46_encode_f32_w13_k4096", "k2rt46_w13ew_out_m1")
ROLES = ("out4encode", "out4ew")
ARGS = (("mid", "bq4", "bsums4", "bgain4"),
        ("y", "blow4", "bq4", "bmeta4", "bsums4", "bgain4"))


def layer(entry, middle, *, w13_out):
    """Require explicit Q4_K output selection and a compatible owner-supplied provider."""
    base = plan.layer(entry, middle)
    pair = base.projection
    if pair.formats[1] != "Q4_K":
        raise ValueError("Q4_K Out required")
    if w13_out.requires(4096, 2048) != SIZES or w13_out.SHAPES[4096, 2048] != NAMES:
        raise ValueError("W13/EW provider mismatch")
    split = len(pair.ROLES) - len(w5.BACK)
    if pair.ROLES[split:] != w5.BACK or pair.ARGS[split:] != w5.ARGS[-len(w5.BACK):]:
        raise ValueError("unexpected original Out layout")

    def back(views, caps, pd):
        mapping = {key: views[name] for key, name in KEYS.items()}
        ops = tuple(w13_out.launches(mapping, caps, pd, 4096, 2048))
        if len(ops) != 2:
            raise ValueError("W13/EW launch count")
        for i, op in enumerate(ops):
            kernel = op.kernel
            if (op.owner != pd or kernel.symbol != NAMES[i] or
                    (kernel.cluster_count, kernel.core_count) != (4, (16, 8)[i]) or
                    op.arguments != tuple(views[name] for name in ARGS[i])):
                raise ValueError("W13/EW output binding")
        return ops

    pair.back = back
    pair.ROLES = pair.ROLES[:split] + ROLES
    pair.ARGS = pair.ARGS[:split] + ARGS
    pair.IMAGES = tuple(dict.fromkeys(pair.ROLES))
    pair.SYMBOLS.update(zip(ROLES, NAMES))
    pair.SYMBOLS = {role: pair.SYMBOLS[role] for role in pair.IMAGES}
    pair.SIZES.update({KEYS[k]: v for k, v in SIZES.items()})
    pair.SIZES = {k: pair.SIZES[k] for keys in pair.ARGS for k in keys if isinstance(k, str)}
    weights = (*pair.WEIGHTS, "blow4", "bmeta4")
    pair.WEIGHTS = tuple(k for k in pair.SIZES if k in weights)
    return plan.Plan(pair, middle)
