# SPDX-License-Identifier: Apache-2.0
"""Host-only same-row diagnostics for plain KL1 2048-wide FFN.

No device access, logging, model reads, or score thresholds. The caller binds
the absolute row, physical row counts, weights, epsilons and default dispatch.
See last-row-order.md for the arithmetic and excluded configurations.
"""
import math
import struct

_F = struct.Struct('<f')
_U = struct.Struct('<I')
_WIDTH = 2048
_STAGES = ('x', 'o', 'res1', 'rms', 'gamma', 'gate', 'up', 'glue', 'down', 'res2', 'final_rms')


def _f(x):
    if not math.isfinite(x) or abs(x) >= 2.**128 or 0 < abs(x) < 2.**-126:
        raise ValueError('outside normal binary32 arithmetic')
    try:
        return _F.unpack(_F.pack(x))[0]
    except OverflowError as error:
        raise ValueError('binary32 overflow') from error


def _bits(x):
    return _U.unpack(_F.pack(x))[0]


def _diff(a, b):
    return sum(_bits(x) != _bits(y) for x, y in zip(a, b, strict=True))


def _sum(values):
    total = 0.
    for v in values:
        total = _f(total + v)
    return total


def rms(row, eps, rows):
    """Return sum, inverse root and pre-gamma output for one actual row."""
    if (type(rows) is not int or not 1 <= rows <= 129 or len(row) != _WIDTH or
            type(eps) not in (float, int) or eps <= 0):
        raise ValueError('RMS geometry or epsilon')
    # 4 x 16 workers. For D2048 only the first 16 partials are nonzero.
    # Generic elementwise instead carries eight sums across all four tiles.
    span = 128 if rows <= 16 else _WIDTH
    parts = []
    for start in range(0, _WIDTH, span):
        lanes = [0.] * 8
        for i, x in enumerate(row[start:start + span]):
            v = _f(x)
            lanes[i % 8] = _f(lanes[i % 8] + _f(v * v))
        parts.append(_sum(lanes))
    total = _sum(parts)
    mean_eps = _f(_f(total / _WIDTH) + _f(eps))
    scale = _f(1. / _f(math.sqrt(mean_eps)))
    return total, scale, tuple(_f(_f(x) * scale) for x in row)


def _m1(x):
    high, scales = [], []
    for i in range(0, _WIDTH, 32):
        block = x[i:i + 32]
        peak = max(map(abs, block))
        scales.append(_f(peak * _f(1. / 127)))
        inv = _f(_f(126.999) / peak) if peak else 0.
        # Adding 12582912.f rounds the separately multiplied value to even.
        high.extend(round(_f(v * inv)) for v in block)
    return high, scales


def _pp(x, fused, away):
    # Separate and single-rounding EW hypotheses; neither is a DMA receipt.
    peak = _f(max(map(abs, x)) + _f(1e-12))
    inv = _f(127. / peak)
    inv_lo = _f(254. * inv)
    high, low = [], []
    for v in x:
        h = round(v * inv if fused else _f(v * inv))
        rem = _f((v * inv_lo if fused else _f(v * inv_lo)) - 254. * h)
        rounded = math.copysign(math.floor(abs(rem) + 0.5), rem) if away else round(rem)
        high.append(h)
        low.append(min(127, max(-127, int(rounded))))
    return high, low, peak


def activation_delta(all_x, last_x):
    """Cross both gamma rows with both encoders. Report counts, not values."""
    if len(all_x) != _WIDTH or len(last_x) != _WIDTH:
        raise ValueError('Gate/Up input extent')
    a, b = tuple(map(_f, all_x)), tuple(map(_f, last_x))
    m, s = _m1(a)
    n, t = _m1(b)
    pp = {}
    for fused in (False, True):
        for away in (False, True):
            hi_a, lo_a, p = _pp(a, fused, away)
            hi_b, lo_b, q = _pp(b, fused, away)
            tag = ('contracted' if fused else 'split') + ('_away' if away else '_even')
            pp[tag] = [_diff(hi_a, hi_b), _diff(lo_a, lo_b)]
            if not fused and not away:
                cross = [_diff(m, hi_a), _diff(n, hi_b)]
    return dict(same_input_high=cross, m1=dict(high=_diff(m, n), scales=_diff(s, t)),
                pp_peak=int(_bits(p) != _bits(q)), pp_codes=pp)


def _decode(side):
    if any(not isinstance(side.get(k), bytes) for k in _STAGES):
        raise ValueError('missing or non-byte row')
    f = len(side['gate']) // 4
    if f not in (5632, 6144):
        raise ValueError('unsupported intermediate width')
    decoded = {}
    for name in _STAGES:
        count = f if name in ('gate', 'up', 'glue') else _WIDTH
        raw = side[name]
        if len(raw) != count * 4:
            raise ValueError('bad extent: ' + name)
        decoded[name] = tuple(map(_f, struct.unpack(f'<{count}f', raw)))
    return decoded


def _orders(row, actual, rows, other, eps):
    s, r, y = rms(row, eps, rows)
    t, q, z = rms(row, eps, other)
    return dict(native_mismatch=_diff(y, actual), alternate_mismatch=_diff(z, actual),
                sum_ulp=_bits(s) - _bits(t), scale_ulp=_bits(r) - _bits(q))


def _residual(side):
    return [_diff((_f(x + y) for x, y in zip(side[a], side[b], strict=True)), side[c])
            for a, b, c in [('x', 'o', 'res1'), ('res1', 'down', 'res2')]]


def compare(all_row, last_row, *, rows, eps, final_eps):
    """Compare little-endian F32 row slices. Caller verifies receipt identity."""
    if type(rows) is not int or not 2 <= rows <= 129:
        raise ValueError('ALL vs LAST requires multiple rows')
    a, b = _decode(all_row), _decode(last_row)
    delta = {name: _diff(a[name], b[name]) for name in _STAGES}
    first = next((k for k in _STAGES if delta[k]), None)
    if first in ('gate', 'up'):
        first = 'gate_up'
    result = dict(first=first, word_differences=delta,
                  residual_mismatches=dict(all=_residual(a), last=_residual(b)),
                  predicted_codes=activation_delta(a['gamma'], b['gamma']))
    for src, dst, epsilon in [('res1', 'rms', eps), ('res2', 'final_rms', final_eps)]:
        result[dst] = dict(all=_orders(a[src], a[dst], rows, 1, epsilon),
                           last=_orders(b[src], b[dst], 1, rows, epsilon))
    return result
