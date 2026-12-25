# SPDX-License-Identifier: Apache-2.0
"""FP32 inputs and double precision, forward KL and label losses."""
import math
import struct
from .integrity import require

def row(data):
    x = struct.unpack("<%df" % (len(data)//4), data)
    require(all(map(math.isfinite, x)), "nonfinite")
    return x


def distribution(x, target):
    peak = max(x)
    z = math.log(math.fsum(math.exp(t-peak) for t in x))
    logp = [(t-peak)-z for t in x]
    return logp, -logp[target], x.index(peak)


def entropy_term(lp, lq, t):
    # p log(p/q) + q - p. Sum the nonnegative remainder directly.
    if t == 0:
        return 0.
    if abs(t) < .01:
        # Taylor remainder of exp(-t) through degree eight.
        s = 1. - t/8.
        for k in range(7,2,-1):
            s = 1. - t*s/k
        return math.exp(lp)*(.5*t*t*s)
    if t > 0:
        return math.exp(lp)*(t+math.expm1(-t))
    return math.exp(lq)*(t*math.exp(t)-math.expm1(t))


def compare(x, y, target):
    require(len(x) == len(y) > target >= 0, "vocab alignment")
    a, n, t = distribution(x, target)
    b, m, u = distribution(y, target)
    changes = [math.fsum((j,-i,x[t],-y[t])) for i,j in zip(x,y)]
    if max(map(abs,changes)) < .125:
        # Avoid subtracting nearly equal rounded log partitions.
        dz = math.log1p(math.fsum(math.exp(lp)*math.expm1(d) for lp,d in zip(a,changes)))
        ratios = [dz-d for d in changes]
    else:
        ratios = [i-j for i,j in zip(a,b)]
    kl = math.fsum(map(entropy_term,a,b,ratios))
    require(math.isfinite(kl) and kl >= 0, "invalid KL")
    return dict(kl=kl, signed_nll=ratios[target], reference_nll=n, candidate_nll=m,
                top1_equal=t == u, linf=max(abs(i-j) for i,j in zip(x,y)),
                rmse=math.sqrt(math.fsum((i-j)**2 for i,j in zip(x,y))/len(x)))


def decimal_check(a, b, target, measured):
    """Independent Decimal log partitions and expectations for one selected FP32 row."""
    from decimal import Context, Decimal, DecimalException, Underflow, localcontext

    x, y = row(a), row(b)
    require(type(target) is int and len(x)==len(y)>target>=0, "decimal row geometry")
    try:
        with localcontext(Context(prec=48)) as ctx:
            ctx.traps[Underflow] = True
            mx, my = Decimal(max(x)), Decimal(max(y))
            zx = zy = fx = fy = Decimal(0)
            for left, right in zip(x,y,strict=True):
                u, v = Decimal(left)-mx, Decimal(right)-my
                w, h = u.exp(), v.exp()
                zx += w
                zy += h
                fx += w*(u-v)
                fy += h*(v-u)
            ratio = (zy/zx).ln()
            forward, reverse = fx/zx+ratio, fy/zy-ratio
            delta = (Decimal(x[target])-mx)-(Decimal(y[target])-my)+ratio
            require(min(forward,reverse)>=0, "unresolved decimal KL")
    except DecimalException as exc:
        raise ValueError("unresolved decimal arithmetic") from exc
    require(math.isclose(measured["kl"],float(forward),rel_tol=5e-12,abs_tol=5e-28),
            "decimal KL disagreement")
    require(math.isclose(measured["signed_nll"],float(delta),rel_tol=5e-12,abs_tol=5e-14),
            "decimal target disagreement")
    return dict(precision=48, kl=str(forward), reverse_kl=str(reverse), signed_nll=str(delta))
