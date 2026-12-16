# SPDX-License-Identifier: Apache-2.0
"""Offline Native17 ABI plans for radix-4 W13. No production selection or binding."""
from compiler.v04.commands import View, BUFFER, Kernel, Launch, Signature, check_launch, check_view
import dense46
import plan

SHAPES = {True: (2048, 12288), False: (4096, 2048)}
ROLES = {True: ('d46enc', 'r4front'), False: ('out4encode', 'r4back')}
SYMBOLS = dict(d46enc=dense46.SYMBOLS['d46enc'], out4encode='k2rt46_encode_f32_w13_k4096',
               r4front='k2rt46b_w13r4_qkvz_m1', r4back='k2rt46b_w13r4_out_m1')
KEYS = {True: ('x','q','sums','gain','r4fw','r4fm','qkvz'),
        False: ('mid','bq4','bsums4','bgain4','r4bw','r4bm','y')}


def contract(front, layout):
    if type(front) is not bool:
        raise ValueError('projection end')
    if layout not in ("original", "normal10"):
        raise ValueError("layout")
    k, n = SHAPES[front]
    x,q,s,g,w,m,y = KEYS[front]
    m += "_" + layout
    sizes = dict(zip((x,q,s,g,w,m,y), (4*k, 4*k+1024, 4*k, 64, k*n, 36*n*(k//256), 4*n)))
    return sizes, ((x,q,s,g), (y,w,q,m,s,g))


def projection(views, caps, pd, *, front, layout):
    if type(pd) is not int or pd not in (0,1):
        raise ValueError('PD')
    sizes, args = contract(front, layout)
    ranges = []
    for key, size in sizes.items():
        v = views.get(key)
        if not isinstance(v, View) or v.owner != pd or v.size != size:
            raise ValueError('view '+key)
        if type(v.owner) is not int or type(v.allocation) is not int or v.allocation < 0:
            raise ValueError('invalid allocation identity')
        if type(caps.get((pd,v.allocation))) is not int:
            raise ValueError('invalid capacity')
        check_view(v, caps, alignment=256)
        ranges.append((v.allocation,v.offset,v.offset+v.size))
    ranges.sort()
    if any(b[0]==a[0] and b[1]<a[2] for a,b in zip(ranges,ranges[1:])):
        raise ValueError('alias')
    ops = []
    for i,(role,keys) in enumerate(zip(ROLES[front],args)):
        widths = tuple(sizes[key] for key in keys)
        def span(actual, widths=widths):
            if actual:
                raise ValueError('fixed shape')
            return widths
        if role == 'd46enc':
            ops.append(dense46._launch('d46enc',views,caps,pd))
            continue
        signature = Signature('w13ew',(),('encode',)) if not i else Signature('radix4',(),(role,))
        kernel = Kernel(signature,SYMBOLS[role],(BUFFER,)*len(keys),4,8 if i else 16,
                        frozenset({'kl1.sdnn' if i else 'kl1.cl'}),span,pointer_alignment=256)
        op = Launch(pd,kernel,tuple(views[k] for k in keys))
        check_launch(op,kernel,caps)
        ops.append(op)
    return tuple(ops)


def check_addresses(views, caps, pd, bases, *, front, layout):
    """Optional offline preflight with owner-supplied PD-local allocation bases."""
    ops = projection(views, caps, pd, front=front, layout=layout)
    spans = []
    for key in contract(front,layout)[0]:
        v = views[key]
        base = bases.get((pd, v.allocation))
        if type(base) is not int or base < 0:
            raise ValueError('missing base')
        first = base + v.offset
        end = first + v.size
        if (not first or first % 256 or end > 1 << 36 or
                first >> 32 != (end - 1) >> 32):
            raise ValueError('physical aperture')
        spans.append((first,end))
    spans.sort()
    if any(left[1] > right[0] for left,right in zip(spans,spans[1:])):
        raise ValueError('physical alias')
    return ops


def layer(entry, middle, *, layout):
    """Produce a fresh command plan. New weights, metadata and binding identities are mandatory."""
    if layout not in ("original", "normal10"):
        raise ValueError("layout")
    original = plan.layer(entry, middle)
    p = original.projection
    front, back = p.formats
    if 'Q5_K' not in p.formats:
        return original
    split = {'Q4_K':3,'Q5_K':4,'IQ4_XS':5}[front]
    head,tail = p.ROLES[:split],p.ROLES[split:]
    ha,ta = p.ARGS[:split],p.ARGS[split:]
    weights = set(p.WEIGHTS)
    if front == 'Q5_K':
        sizes,args = contract(True,layout)
        p.SIZES.update(sizes)
        head = (*ROLES[True], 'd46ba')
        ha = (*args,dense46.ARGS['d46ba'])
        weights.update(('r4fw','r4fm_'+layout))
        def first(v,caps,pd):
            return (*projection(v,caps,pd,front=True,layout=layout),dense46._launch('d46ba',v,caps,pd))
        p.front = first
    if back == 'Q5_K':
        sizes,ta = contract(False,layout)
        p.SIZES.update(sizes)
        weights.update(('r4bw','r4bm_'+layout))
        tail = ROLES[False]
        p.back = lambda v,caps,pd: projection(v,caps,pd,front=False,layout=layout)
    p.ROLES = head+tail
    p.ARGS = ha+ta
    p.IMAGES = tuple(dict.fromkeys(p.ROLES))
    p.SYMBOLS.update(SYMBOLS)
    p.SYMBOLS = {role:p.SYMBOLS[role] for role in p.IMAGES}
    p.SIZES = {key:p.SIZES[key] for group in p.ARGS for key in group if isinstance(key,str)}
    p.WEIGHTS = tuple(k for k in p.SIZES if k in weights)
    return plan.Plan(p, middle)
