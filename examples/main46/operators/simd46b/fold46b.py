# SPDX-License-Identifier: Apache-2.0
"""Opt-in CL SIMD8 fold for the original W5 storage and Native17 views."""
import w5
from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch

SYMBOL = 'k2rt46b_w8_q5_simd_m1'
ROLE = 'w5simd46b'
SHAPES = {(2048, 12288): 2, (4096, 2048): 6}


def fold(views, caps, pd, k, n):
    """One launch, accepting only P, original headers, aux and Y for this shape."""
    if type(k) is not int or type(n) is not int or (k, n) not in SHAPES:
        raise ValueError('unsupported shape')
    index = SHAPES[k, n]
    w5.validate(views, caps, pd, (index,))
    names = w5.ARGS[index][:4]
    if w5.ARGS[index][4:] != (k, n):
        raise ValueError('base ABI drift')

    def spans(actual):
        if actual != (k, n):
            raise ValueError('scalar drift')
        return tuple(w5.SIZES[key] for key in names)
    kernel = Kernel(Signature('dense', (), (ROLE,)), SYMBOL, (BUFFER,)*4+(U32,)*2,
                    4, 16, frozenset({'kl1.cl'}), spans, pointer_alignment=256)
    op = Launch(pd, kernel, tuple(views[key] for key in names)+(k, n))
    check_launch(op, kernel, caps)
    return op


def projection(views, caps, pd, k, n):
    """One F32 input to one F32 output. The caller owns submission and waiting."""
    last = SHAPES.get((k, n))
    if last is None:
        raise ValueError('unsupported shape')
    w5.validate(views, caps, pd, range(last-2, last+1))
    return (w5._launch(last-2, views, caps, pd), w5._launch(last-1, views, caps, pd),
            fold(views, caps, pd, k, n))


def layer(entry, middle):
    """Apply only to Q5_K ends, even when Q4_K Out uses the legacy W8 bridge."""
    import plan
    p = plan.layer(entry, middle)
    pair = p.projection
    front, back = pair.formats
    if 'Q5_K' not in pair.formats:
        raise ValueError('no Q5_K projection in this layer')
    roles = list(pair.ROLES)
    if front == 'Q5_K':
        def emit_front(v, caps, pd):
            w5.validate(v, caps, pd, range(4))
            return (*projection(v, caps, pd, 2048, 12288), w5._launch(3, v, caps, pd))
        pair.front = emit_front
        roles[2] = ROLE
    if back == 'Q5_K':
        pair.back = lambda v, caps, pd: projection(v, caps, pd, 4096, 2048)
        roles[-1] = ROLE
    pair.ROLES = tuple(roles)
    pair.IMAGES = tuple(dict.fromkeys(roles))
    pair.SYMBOLS[ROLE] = SYMBOL
    pair.SYMBOLS = {r: pair.SYMBOLS[r] for r in pair.IMAGES}
    return p
