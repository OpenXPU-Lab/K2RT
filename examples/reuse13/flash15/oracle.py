# SPDX-License-Identifier: Apache-2.0
"""Independent CPU arithmetic and exact checks around the two Flash calls."""

from math import exp, fsum, isfinite, sqrt
from struct import pack, unpack, unpack_from

from examples.reuse13.flash15.graph import CHANNELS, CLASSES, HEADS, KEYS, MATRIX, PREFIX, ROW_SIZE, TOKENS, network
from examples.reuse13.flash14 import compare_output, require
from tensor.kl1_rows12.contract import ADD, physical, reference as row_reference


def project(a, weight):
    rows = []
    for token in range(TOKENS):
        values = tuple(value for g in range(weight.k // 32)
                       for value in unpack_from("<32b", a, (g * TOKENS + token) * 32))
        y = [sum(x * w for x, w in zip(values, col, strict=True)) * 2.0 ** weight.exponent
             for col in weight.codes]
        rows.append(pack(f"<{len(y)}f", *y).ljust(ROW_SIZE, b"\0"))
    return b"".join(rows)


def layout(parts, rows):
    words = []
    for head in range(HEADS):
        source = parts[head // 2]
        for row in range(TOKENS):
            offset = row * ROW_SIZE + (head % 2) * CHANNELS * 4
            values = unpack_from(f"<{CHANNELS}f", source, offset)
            require(all(map(isfinite, values)), "Flash15 nonfinite projection")
            words.extend(values)
        words.extend([0.0] * ((rows - TOKENS) * CHANNELS))
    data = pack(f"<{len(words)}e", *words)
    numeric = unpack(f"<{len(words)}e", data)
    peak = pack("<f", max(map(abs, numeric))).ljust(64, b"\0")
    return data, peak


def softmax(q, k, v):
    q = unpack(f"<{len(q) // 2}e", q)
    k = unpack(f"<{len(k) // 2}e", k)
    v = unpack(f"<{len(v) // 2}e", v)
    output = []
    for query, limit in enumerate(PREFIX):
        for head in range(HEADS):
            start = (head * TOKENS + query) * CHANNELS
            q_row = q[start:start + CHANNELS]
            offsets = tuple((head * KEYS + key) * CHANNELS for key in range(limit))
            scores = [fsum(a * b for a, b in zip(q_row, k[i:i + CHANNELS], strict=True)) / sqrt(CHANNELS)
                      for i in offsets]
            top = max(scores)
            weights = [exp(s - top) for s in scores]
            normalizer = fsum(weights)
            output.extend(fsum(w * v[i + col] for w, i in zip(weights, offsets, strict=True)) / normalizer
                          for col in range(CHANNELS))
    return tuple(output)


def split(y):
    return tuple(b"".join(y[(row * 2 + part) * ROW_SIZE:(row * 2 + part + 1) * ROW_SIZE]
                          for row in range(TOKENS)) for part in range(2))


class Cpu:
    @staticmethod
    def constant(data):
        return data

    def rows(self, x, n, shift, *, flags=0, residual=None):
        shape = physical((TOKENS, n, shift + 32, flags | (ADD if residual is not None else 0)))
        y, codes, status = row_reference(shape, x, residual if residual is not None else bytes(MATRIX))
        require(not any(status), "Flash15 CPU row status")
        return y, codes

    project = staticmethod(project)

    def attention(self, parts):
        qkv = tuple(layout(halves, rows)[0] for halves, rows in zip(parts, (TOKENS, KEYS, KEYS), strict=True))
        direct = softmax(*qkv)
        return split(pack(f"<{len(direct)}f", *direct))

    def gather(self, source):
        shape = physical((TOKENS, 0, TOKENS, CLASSES), "gather")
        return row_reference(shape, source)[0]


def logical_output(buffer):
    count = TOKENS * CLASSES * 4
    require(not any(buffer[count:]), "Flash15 output padding changed")
    return buffer[:count]


def compare_logits(actual, expected):
    got, ref = (unpack(f"<{TOKENS * CLASSES}f", x) for x in (actual, expected))
    require(all(map(isfinite, got)), "Flash15 nonfinite output")
    errors = [a - b for a, b in zip(got, ref, strict=True)]
    rel = sqrt(fsum(x * x for x in errors) / fsum(x * x for x in ref))
    maximum = max(map(abs, errors))
    require(rel <= 0.03 and maximum <= 0.08, f"Flash15 full graph CPU tolerance {(rel, maximum)}")
    top_got, top_ref = (tuple(max(range(CLASSES), key=lambda c: x[t * CLASSES + c]) for t in range(TOKENS))
                        for x in (got, ref))
    require(top_got == top_ref, "Flash15 classifier top1 differs")
    return dict(rel_l2=rel, max_abs=maximum, top1=top_got, bitwise=(actual == expected))


def inspect(graph, read):
    for shape, (left, right, *outputs) in graph.check_rows:
        expected = row_reference(shape, read(left), read(right))
        require(not any(expected[-1]) and tuple(map(read, outputs)) == expected,
                f"Flash15 exact rows check at allocation {outputs[0].allocation}")
    for codes, weights, output in graph.check_products:
        require(read(output) == project(read(codes), weights), f"Flash15 exact projection at allocation {output.allocation}")
    flash_checks = []
    for records, output, ranges, halves in graph.check_attention:
        qkv = []
        for inputs, target, peak in records:
            data, expected_peak = layout(tuple(map(read, inputs)), target.size // (HEADS * CHANNELS * 2))
            require(read(target) == data and read(peak) == expected_peak, "Flash15 upstream layout or range")
            qkv.append(data)
        q = qkv[0]
        stride = TOKENS * CHANNELS
        head_max = [max(map(abs, unpack_from(f"<{stride}e", q, head * stride * 2))) for head in range(HEADS)]
        require(read(ranges) == b"".join(pack("<f", value).ljust(32, b"\0") for value in head_max),
                "Flash15 upstream Q range")
        attended = read(output)
        flash_checks.append(compare_output(attended, softmax(*qkv), PREFIX))
        require(tuple(map(read, halves)) == split(attended), "Flash15 downstream layout")
    shape, source, output = graph.check_gather
    result = read(output)
    require(result == row_reference(shape, read(source))[0], "Flash15 exact classifier gather")
    return logical_output(result), flash_checks


def check_device(graph, read, x):
    final, flash_checks = inspect(graph, read)
    full = compare_logits(final, logical_output(network(Cpu(), x)))
    require(full["bitwise"], "Flash15 calibrated classifier differs from the full CPU graph")
    return final, dict(flash=flash_checks, full=full)
