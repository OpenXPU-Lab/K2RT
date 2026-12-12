"""Independent ordered FP32 Q8_0 reference and exact panel validation."""
from io import BytesIO

import numpy as np

from compiler.v04.q8_panel import PanelShape, packed_q8_chunks


def operands(weights, activation, rows, columns, tokens):
    blocks = np.frombuffer(weights, dtype=np.uint8).reshape(rows, columns // 32, 34)
    scale = np.frombuffer(blocks[..., :2].copy().tobytes(), dtype="<f2").reshape(rows, columns // 32)
    x = np.frombuffer(activation, dtype="<f4").reshape(tokens, columns)
    exp = (x.view("<u4") >> 23) & 255
    nonzero = x.view("<u4") & 0x7fffffff
    if not np.isfinite(scale).all() or np.any((nonzero != 0) & ((exp < 48) | (exp > 216))):
        raise ValueError("require finite binary16 scale and finite FP32 activation in the certified exponent domain")
    return blocks, scale.astype(np.float32), x


def ordered(blocks, scales, x):
    n, groups, _ = blocks.shape
    result = np.zeros((len(x), n), dtype=np.float32)
    product = np.empty_like(result)
    for block in range(groups):
        quant = blocks[:, block, 2:].view(np.int8).astype(np.float32)
        dequant = np.multiply(scales[:, block, None], quant)
        for col in range(32):
            np.multiply(x[:, block * 32 + col, None], dequant[None, :, col], out=product)
            np.add(result, product, out=result)
    return result.astype("<f4", copy=False).tobytes()


def panel_weights(weights, rows, columns):
    shape = PanelShape(rows, columns)
    packed = b"".join(chunk for _, chunk in packed_q8_chunks(BytesIO(weights), 0, shape, 1 << 20))
    restored = np.frombuffer(packed, dtype=np.uint8).reshape(rows // 32, columns // 128, 32, 4, 34)
    if restored.transpose(0, 2, 1, 3, 4).tobytes() != weights:
        raise ValueError("Q8_0 panel round trip changed data")
    return packed


def panel_x(x):
    padded = (len(x) + 7) // 8 * 8
    packed = np.zeros((x.shape[1], padded), dtype="<f4")
    packed[:, :len(x)] = x.T
    if packed[:, :len(x)].T.tobytes() != x.tobytes():
        raise ValueError("activation panel round trip changed FP32 words")
    return packed.tobytes()
