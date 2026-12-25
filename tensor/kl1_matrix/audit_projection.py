"""Compare a captured Q8_0 projection at its encoding, product and sum boundaries."""

from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np


TERM_ORDER = {1: ((0, 0),), 3: ((0, 0), (0, 1), (1, 0)),
              4: ((0, 0), (0, 1), (1, 0), (1, 1)),
              6: ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0))}


def error(actual, reference):
    a, b = actual.astype(np.float64), reference.astype(np.float64)
    change = a - b
    ref = b.ravel()
    norm = np.linalg.norm(ref)
    return dict(relative_l2=float(np.linalg.norm(change) / norm) if norm else None,
                max_absolute=float(np.max(np.abs(change))),
                fitted_gain=float(a.ravel() @ ref / (ref @ ref)) if norm else None,
                changed_words=int(np.count_nonzero(a != b)))


def code_scale(metadata):
    if metadata.ndim == 1:
        return metadata
    if metadata.ndim != 2 or metadata.shape[1] not in (4, 16):
        raise ValueError("expected one or several repeated FP32 max words per plane")
    if not np.all(metadata == metadata[:, :1]):
        raise ValueError("max words differ within a plane")
    return metadata[:, 0]


def round_away(values):
    magnitude = np.abs(values)
    truncated = np.trunc(magnitude)
    return np.copysign(truncated + (magnitude - truncated >= 0.5), values).astype(np.int8)


def finite_positive(values):
    return bool(np.isfinite(values).all() and (values > 0).all())


def analyze(data):
    raw = np.asarray(data["raw_q8"], dtype=np.uint8)
    original_x = np.asarray(data["x_f32"], dtype=np.float32)
    a, w = np.asarray(data["a_codes"]), np.asarray(data["w_codes"])
    amax = code_scale(np.asarray(data["a_max"], dtype=np.float32))
    wmax = code_scale(np.asarray(data["w_max"], dtype=np.float32))
    y = np.asarray(data["product_f32"], dtype=np.float32)
    final = np.asarray(data["output_f32"], dtype=np.float32)
    if a.dtype != np.int8 or w.dtype != np.int8 or a.ndim != 3 or w.ndim != 3:
        raise ValueError("a_codes and w_codes must be signed int8 [plane,row,k]")
    ma, physical_m, k = a.shape
    mw, n, kw = w.shape
    m, kx = original_x.shape
    terms = TERM_ORDER.get(y.shape[0])
    if (not terms or y.shape != (len(terms), physical_m, n) or final.shape != (m, n) or
            not 0 < m <= physical_m or not k or k % 32 or k != kw or k != kx or
            raw.size != n * k // 32 * 34 or ma != mw or ma != max(max(t) for t in terms) + 1 or
            amax.shape != (ma,) or wmax.shape != (mw,) or not finite_positive(amax) or not finite_positive(wmax)):
        raise ValueError("capture does not match projection geometry and scale ABI")
    if not all(np.isfinite(v).all() for v in (original_x, y, final)) or (a == -128).any() or (w == -128).any():
        raise ValueError("nonfinite floats or out-of-domain signed codes")
    blocks = raw.reshape(n, k // 32, 34)
    scales = np.ascontiguousarray(blocks[:, :, :2]).view("<f2").reshape(n, k // 32).astype(np.float64)
    if not np.isfinite(scales).all():
        raise ValueError("nonfinite original FP16 Q8_0 block scale")
    original_w = (scales[:, :, None] * blocks[:, :, 2:].view(np.int8)).reshape(n, k)
    absolute_weight = float(np.abs(original_w).max()) or 1.
    w64 = wmax.astype(np.float64) / 127.
    a64 = amax.astype(np.float64) / 127.
    w32 = (wmax / np.float32(127.)).astype(np.float64)
    a32 = (amax / np.float32(127.)).astype(np.float64)
    first_old = round_away(original_w / (absolute_weight / 127.))
    first_triple = round_away(original_w / float(np.float32(absolute_weight) / np.float32(127.)))
    old_code_changes = np.count_nonzero(w[0] != first_old)
    triple_code_changes = np.count_nonzero(w[0] != first_triple)

    q8_reference = original_x.astype(np.float64) @ original_w.T
    terms_measurement = []
    predicted64, predicted32 = [], []
    for i, (ai, wi) in enumerate(terms):
        # Integer dot intermediates stay below 2^53. All FP64 dot operations
        # here therefore have an exact integer result, including partial sums.
        dot = a[ai].astype(np.float64) @ w[wi].astype(np.float64).T
        p64 = (dot * (a64[ai] * w64[wi])).astype(np.float32)
        p32 = (dot * (a32[ai] * w32[wi])).astype(np.float32)
        predicted64.append(p64[:m])
        predicted32.append(p32[:m])
        terms_measurement.append(dict(term=[ai, wi], expected_product_scale_f64=float(a64[ai] * w64[wi]),
                                      expected_product_scale_from_f32_steps=float(a32[ai] * w32[wi]),
                                      device_vs_int_dot_f64_step=error(y[i], p64),
                                      device_vs_int_dot_f32_step=error(y[i], p32),
                                      padded_nonzero=int(np.count_nonzero(y[i, m:]))))

    def ordered(values):
        total = values[0].copy()
        for product in values[1:]:
            np.add(total, product, out=total)
        return total

    first_delta = original_w - w[0] * w32[0]
    result = dict(
        shape=dict(n=n, k=k, m=m, physical_m=physical_m),
        weight_max=wmax.tolist(), activation_max=amax.tolist(),
        source_abs_weight_max=absolute_weight, source_abs_activation_max=float(np.abs(original_x).max()),
        weight_code0_diff_original_f64_step=int(old_code_changes),
        weight_code0_diff_triple_f32_step=int(triple_code_changes),
        weight_code0_residual_absmax_f32_step=float(np.abs(first_delta).max()),
        activation_codes_nonzero_in_pad=int(np.count_nonzero(a[:, m:])),
        activation_decode=error(np.einsum("p,pij->ij", a32, a[:, :m]), original_x),
        weight_decode=error(np.einsum("p,pij->ij", w32, w), original_w),
        products=terms_measurement,
        final_vs_ordered_sdk_terms=error(final, ordered(y[:, :m])),
        final_vs_original_q8_high_precision=error(final, q8_reference),
        ordered_integer_terms_f64_step_vs_original=error(ordered(predicted64), q8_reference),
        ordered_integer_terms_f32_step_vs_original=error(ordered(predicted32), q8_reference),
    )
    if "reference_f32" in data:
        reference = np.asarray(data["reference_f32"], dtype=np.float32)
        if reference.shape != (m, n) or not np.isfinite(reference).all():
            raise ValueError("reference_f32 shape and finiteness")
        result["original_baseline_vs_high_precision"] = error(reference, q8_reference)
        result["final_vs_original_baseline"] = error(final, reference)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=str,
                        help="NPZ with raw_q8, x_f32, a_codes, w_codes, a_max, w_max, product_f32, output_f32")
    args = parser.parse_args()
    with open(args.capture, "rb") as handle:
        digest = sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as data:
            result = analyze(data)
    print(json.dumps(dict(sha256=digest.hexdigest(), **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
