# SPDX-License-Identifier: Apache-2.0
"""ABI and image identity of the qualified ordered KL1 column pipeline."""

from hashlib import sha256


SYMBOL = "k2rt_block8"
CLUSTERS, CORES = 4, 8
ORDERED = 1
WORDS = 13
ALIGNMENT = 64
K_GROUP = 32
N_ALIGN, N_MAX = 128, 4096
MODE_BITS = {16: (8, 8), 18: (8, 4), 19: (4, 4)}
SCALE_BYTES = {"f16": 2, "f32": 4}
FEATURES = frozenset({"kl1.cl4.core8", "kl1.le", "kl1.global.dma"})
FP32_FEATURES = FEATURES | {"kl1.flow.scale.f32"}
IMAGE_SHA256 = "1e7dc19aa38cc6d400b7366595ba3025835044fc9f04d1ea444251bb5cf4b8ae"


def formats(mode):
    if type(mode) is not int or mode not in MODE_BITS:
        raise ValueError("unsupported ordered SDNN matrix mode")
    return MODE_BITS[mode]


def group_count(k, mode):
    formats(mode)
    limit = 32 if mode == 16 else 64
    if type(k) is not int or not K_GROUP <= k <= limit * K_GROUP or k % K_GROUP:
        raise ValueError("K must be a whole K32 group within the mode's SRAM limit")
    return k // K_GROUP


def scale_bytes(scale_dtype):
    if not isinstance(scale_dtype, str) or scale_dtype not in SCALE_BYTES:
        raise ValueError("packed weight scales require f16 or f32")
    return SCALE_BYTES[scale_dtype]


def activation_rows(m, layout):
    if layout == "padded":
        return K_GROUP
    if layout == "compact":
        return (m + 3) & ~3
    raise ValueError("activation layout")


def spans(arguments, scale_dtype="f16", layout="padded"):
    """Return the byte extents in x, w, wscale, y pointer order."""
    m, n, groups, mode, order = arguments
    if any(type(arg) is not int for arg in arguments):
        raise ValueError("the ordered flow ABI requires integer scalars")
    a_bits, w_bits = formats(mode)
    group_count(groups * K_GROUP, mode)
    if not (1 <= m <= 32 and m * groups <= 64 and N_ALIGN <= n <= N_MAX and n % N_ALIGN == 0
            and order == ORDERED):
        raise ValueError("ordered flow tile exceeds the physical M/N or SRAM geometry")
    if layout == "compact" and scale_dtype != "f16":
        raise ValueError("compact activation image requires FP16 scales")
    rows = K_GROUP + (groups - 1) * activation_rows(m, layout)
    return (rows * (K_GROUP * a_bits // 8),
            n * groups * (K_GROUP * w_bits // 8),
            n * groups * scale_bytes(scale_dtype), m * n * 4)


def require_image(payload):
    """Bind a raw image to the previously reviewed ordered-flow machine code."""
    if sha256(payload).hexdigest() != IMAGE_SHA256:
        raise ValueError("ordered flow image differs from the qualified linked image")
