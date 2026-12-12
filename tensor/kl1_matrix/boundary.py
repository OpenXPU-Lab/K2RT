"""Inspect the first completed matrix projection without saving tensor payloads."""

from dataclasses import replace
from hashlib import sha256

import numpy as np

from compiler.v04 import matrix
from compiler.v04.commands import Launch, View, Wait
from .audit_projection import analyze


def _origin(view):
    return view.owner, view.allocation, view.offset


def _first_projection(commands, logical_m):
    try:
        fc_index, fc = next((i, op) for i, op in enumerate(commands)
                            if isinstance(op, Launch) and op.kernel == matrix.FC)
        sum_index, add = next((i, op) for i, op in enumerate(commands[fc_index + 1:], fc_index + 1)
                              if isinstance(op, Launch) and op.kernel in (matrix.SUM, matrix.SIX))
    except StopIteration as error:
        raise ValueError("first matrix projection or its sum is missing") from error
    tail = commands[sum_index + 1:]
    if fc.owner != add.owner or not tail or not all(isinstance(op, Wait) for op in tail) or not any(
            op.owner == fc.owner for op in tail):
        raise ValueError("first matrix sum must be followed by its owner wait at the diagnostic boundary")

    a, amax, weights, products, physical_m, n, k, terms = fc.arguments
    planes = {1: 1, 3: 2, 4: 2, 6: 3}.get(terms)
    if not planes or not 0 < logical_m <= physical_m or physical_m != 32 or n % 32 or k % 32 or not n or not k:
        raise ValueError("unsupported first matrix projection shape")
    if terms == 6 and add.kernel == matrix.SIX:
        partials, output, elements = add.arguments[:6], add.arguments[6], add.arguments[7]
        if elements != logical_m * n:
            raise ValueError("six-term sum does not cover the requested logical rows")
        output_pitch = n
    elif terms != 6 and add.kernel == matrix.SUM:
        partials, output = add.arguments[:4], add.arguments[4]
        rows, width, pitch, output_pitch, sum_terms = add.arguments[5:]
        if (rows, width, pitch, sum_terms) != (logical_m, n, n, terms):
            raise ValueError("matrix sum dimensions disagree with first FC")
    else:
        raise ValueError("first matrix FC and sum use different term counts")
    product_bytes = physical_m * n * 4
    expected = tuple(View(products.owner, products.allocation,
                          products.offset + terms * 64 + min(i, terms - 1) * product_bytes, product_bytes)
                     for i in range(len(partials)))
    if tuple(partials) != expected or not isinstance(output, View) or output_pitch < n:
        raise ValueError("sum does not read the first FC products")

    metadata_slots = {matrix.SHORT: 3, matrix.ENCODE: 4, matrix.TRIPLE: 5}
    source_x = None
    for op in reversed(commands[:fc_index]):
        if not isinstance(op, Launch) or op.owner != fc.owner or op.kernel not in metadata_slots:
            continue
        if _origin(op.arguments[metadata_slots[op.kernel]]) == _origin(amax):
            source_x = op.arguments[0]
            break
    if source_x is None or source_x.size != logical_m * k * 4:
        raise ValueError("no encoding launch for the first FC input and scales")
    return fc.owner, planes, physical_m, n, k, terms, output_pitch, source_x, a, amax, weights, products, output


def measure(native, commands, weights, model, logical_m):
    """Return first-projection accuracy and device-to-host bytes after the caller's wait."""
    (owner, planes, physical_m, n, k, terms, pitch,
     source_x, a, amax, weight_view, products, output) = _first_projection(tuple(commands), logical_m)
    matching = [weight for weight in weights if weight.view == weight_view]
    if len(matching) != 1 or not 0 <= matching[0].file_offset < 1 << 63:
        raise ValueError("first matrix weight must be one real, unsplit model file extent")

    raw_bytes = n * k // 32 * 34
    position = model.tell()
    try:
        model.seek(matching[0].file_offset)
        raw = model.read(raw_bytes)
    finally:
        model.seek(position)
    if len(raw) != raw_bytes:
        raise ValueError("truncated first Q8_0 weight")

    def read(view, size):
        if view.size != size:
            raise ValueError("first matrix device span disagrees with its encoding")
        value = native.download(view)
        if len(value) != size:
            raise ValueError("short first matrix device download")
        return value

    xb = read(source_x, logical_m * k * 4)
    ab = read(a, planes * physical_m * k)
    amb = read(amax, planes * 64)
    wb = read(weight_view, planes * (n * k + 64))
    pb = read(products, terms * (physical_m * n * 4 + 64))
    logical_span = ((logical_m - 1) * pitch + n) * 4
    if output.size < logical_span:
        raise ValueError("first matrix output cannot contain all logical rows")
    yb = read(replace(output, size=logical_span), logical_span)
    w_code_bytes, p_scale_bytes = planes * n * k, terms * 64
    stats = analyze(dict(
        raw_q8=np.frombuffer(raw, np.uint8),
        x_f32=np.frombuffer(xb, dtype="<f4").reshape(logical_m, k),
        a_codes=np.frombuffer(ab, np.int8).reshape(planes, physical_m, k),
        a_max=np.frombuffer(amb, dtype="<f4").reshape(planes, 16),
        w_codes=np.frombuffer(wb, np.int8, count=w_code_bytes).reshape(planes, n, k),
        w_max=np.frombuffer(wb, dtype="<f4", offset=w_code_bytes).reshape(planes, 16),
        product_f32=np.frombuffer(pb, dtype="<f4", offset=p_scale_bytes).reshape(terms, physical_m, n),
        output_f32=np.ndarray((logical_m, n), dtype="<f4", buffer=yb, strides=(pitch * 4, 4)),
    ))
    reported_bits = np.frombuffer(pb, dtype="<u4", count=terms * 16).reshape(terms, 16)
    reported = reported_bits[:, :4].view("<f4")
    if not np.isfinite(reported).all():
        raise ValueError("nonfinite SDK output max in the four active words")
    stats.update(owner=owner, terms=terms, source_file_offset=matching[0].file_offset,
                 sdk_output_max_first_four_words=reported.tolist(),
                 sdk_output_max_first_four_bits=reported_bits[:, :4].tolist(),
                 sdk_output_max_padding_nonzero=int(np.count_nonzero(reported_bits[:, 4:])),
                 sha256={label: sha256(data).hexdigest() for label, data in (
                     ("raw_q8", raw), ("x_f32", xb), ("a_codes", ab), ("a_max", amb),
                     ("encoded_weights", wb), ("sdk_scales_and_products", pb), ("output", yb))})
    return stats, sum(map(len, (xb, ab, amb, wb, pb, yb)))
