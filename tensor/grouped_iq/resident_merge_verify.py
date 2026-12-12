"""Verify the resident expert merge against pinned capture data and negative cases."""

import argparse
import ctypes as c
import hashlib
import json
import struct
from pathlib import Path


WIDTH, SLOTS = 2048, 8
PLANE, DOWN = WIDTH * 4, WIDTH * 4 * SLOTS
RECEIPTS, GENERATION = 1024, 0x1234000065


def sha(data):
    return hashlib.sha256(data).hexdigest()


def required(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"capture identity mismatch {path}")
    return data


def reference(scores, down):
    def fp32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    values = struct.unpack(f"<{WIDTH * SLOTS}f", down)
    weighted = []
    for slot, score in enumerate(scores):
        weighted.append([fp32(score * value) for value in values[slot * WIDTH:(slot + 1) * WIDTH]])
    words = weighted[0]
    for slot in range(1, SLOTS):
        words = [fp32(a + b) for a, b in zip(words, weighted[slot])]
    return struct.pack(f"<{WIDTH}f", *words)


class NativeRange(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in ("address", "bytes", "owner", "id")]


def verify(library, evidence):
    gfx = evidence / "device/qwen-gfx-01/qwen"
    original = evidence / "grouped_iq"
    mock = original / "gl2t2"
    route_meta = json.loads((original / "gfxabi/graph.json").read_bytes())
    ids = json.loads((gfx / "hook.json").read_bytes())["ids"]
    assert ids == route_meta["hook"]["ids"]
    raw = required(gfx / "result.bin", "1e710d748b3c48e5aab8cb6c3aaddce6b03293970435023243dadcc7538c9203")
    scores_bytes = (mock / "route.bin").read_bytes()
    scores = struct.unpack("<8f", scores_bytes)
    expected = reference(scores, raw)
    assert expected == (mock / "sum.bin").read_bytes()
    assert raw == (mock / "y.bin").read_bytes()

    binding = c.CDLL(str(library.resolve()))
    binding.mock_prepare.argtypes = [c.c_uint64, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
    binding.mock_args.argtypes = [c.POINTER(NativeRange), c.c_void_p]
    binding.mock_check.argtypes = [c.c_uint64, c.c_void_p, c.c_uint32]
    binding.mock_merge.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_uint, c.c_uint32]
    binding.mock_merge.restype = None
    blank_route = bytes(128)
    blank_output = bytes([0xA5]) * (PLANE + RECEIPTS)

    def prepare(selected, planes, weights, generation=GENERATION, valid=True):
        record = c.create_string_buffer(blank_route, len(blank_route))
        status = binding.mock_prepare(generation, struct.pack("<8I", *selected),
                                      struct.pack("<8I", *planes), struct.pack("<8f", *weights), record)
        assert status == (0 if valid else -1)
        if not valid:
            assert record.raw == blank_route
        return record.raw

    def run(record, values, output=blank_output, topology=16, mask=0xFFFF):
        result = c.create_string_buffer(output, len(output))
        counters = (c.c_uint64 * 3)()
        binding.mock_merge(record, values, result, counters, topology, mask)
        return result.raw, list(counters)

    def check(output, generation=GENERATION, extent=RECEIPTS):
        return binding.mock_check(generation, output[PLANE:], extent)

    order = [5, 6, 3, 4, 7, 1, 0, 2]
    permutations = [list(range(SLOTS)), order, list(reversed(range(SLOTS))),
                    sorted(range(SLOTS), key=ids.__getitem__)]
    outputs = []
    for permutation in permutations:
        record = prepare(ids, [ids[p] for p in permutation], scores)
        physical = b"".join(raw[p * PLANE:(p + 1) * PLANE] for p in permutation)
        result, counters = run(record, physical)
        assert check(result) == 0 and result[:PLANE] == expected
        assert counters == [2048, 65536, 9216]
        outputs.append(result)

    # FP32 left-fold is observable even when the mathematical sum is identical.
    exact_values = [2.0 ** 25, 1.0, -(2.0 ** 25), 1.0, -0.0, -0.0, -0.0, -0.0]
    extremes = b"".join(struct.pack(f"<{WIDTH}f", *[value] * WIDTH) for value in exact_values)
    exact_weights = [1.0] * SLOTS
    extreme, _ = run(prepare(ids, ids, exact_weights), extremes)
    assert check(extreme) == 0 and extreme[:PLANE] == struct.pack(f"<{WIDTH}f", *[1.0] * WIDTH)
    exact_order = [0, 2, 1, 3, 4, 5, 6, 7]
    changed, _ = run(prepare([ids[p] for p in exact_order], ids, exact_weights), extremes)
    assert check(changed) == 0 and changed[:PLANE] == struct.pack(f"<{WIDTH}f", *[2.0] * WIDTH)
    negative_zero = struct.pack(f"<{WIDTH * SLOTS}f", *[-0.0] * (WIDTH * SLOTS))
    zero, _ = run(prepare(ids, ids, exact_weights), negative_zero)
    assert check(zero) == 0 and zero[:PLANE] == negative_zero[:PLANE]
    # Separate FP32 multiplication rounds to 1 before subtracting 1. A
    # contracted multiply-add would leave a nonzero low-order residual.
    fma_inputs = struct.pack(f"<{WIDTH * SLOTS}f", *(
        [-1.0] * WIDTH + [1.0 - 2.0 ** -23] * WIDTH + [0.0] * (WIDTH * 6)))
    fma, _ = run(prepare(ids, ids, [1.0, 1.0 + 2.0 ** -23, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), fma_inputs)
    assert check(fma) == 0 and fma[:PLANE] == bytes(PLANE)

    route = prepare(ids, ids, scores)
    changes = [(0, 0), (1, 2), (2, 0), (3, 0), (4, 256), (5, ids[0]),
               (12, ids[1]), (19, 999), (20, 0x7F800000), (21, 0x7FC00000),
               (22, 0xBF800000), (28, 1)]
    bad_routes = []
    for index, value in changes:
        if index == 2:
            continue  # The generation high word remains nonzero.
        altered = bytearray(route)
        struct.pack_into("<I", altered, index * 4, value)
        if index == 3:
            struct.pack_into("<I", altered, 2 * 4, 0)
        bad_routes.append(bytes(altered))
    bad_routes.append(route[:80] + bytes(32) + route[112:])
    for invalid in bad_routes:
        output, counters = run(invalid, raw, outputs[0])
        assert check(output) == -6 and output[:PLANE] == expected
        assert counters == [2048, 0, 1024]

    for word in (0x7F800000, 0x7FC00000):
        bad_down = struct.pack("<I", word) + raw[4:]
        output, counters = run(route, bad_down)
        assert check(output) == -6 and output[:512] == blank_output[:512]
        assert counters == [2048, 65536, 8704]
    overflow = struct.pack("<I", 0x7f7fffff) + raw[4:]
    output, _ = run(prepare(ids, ids, [2.0] + list(scores[1:])), overflow)
    assert check(output) == -6
    stale, counters = run(prepare(ids, ids, scores, GENERATION + 1), raw, outputs[0], mask=0xFFFE)
    assert check(stale, GENERATION + 1) == -6 and counters == [1920, 61440, 8640]
    skipped, counters = run(prepare(ids, ids, scores, GENERATION + 1), raw, outputs[0], topology=15)
    assert skipped == outputs[0] and check(skipped, GENERATION + 1) == -6 and counters == [0, 0, 0]
    assert check(outputs[0], GENERATION + 1) == -6 and check(outputs[0], extent=RECEIPTS - 1) == -1
    forged = bytearray(outputs[0])
    forged[PLANE + 64:PLANE + 128] = forged[PLANE:PLANE + 64]
    assert check(bytes(forged)) == -6
    prepare(ids, ids, scores, 0, valid=False)
    prepare(ids, ids, [0.0] * SLOTS, valid=False)
    prepare(ids, [ids[1]] * SLOTS, scores, valid=False)

    ranges = (NativeRange * 3)(NativeRange(0x1000, 128, 41, 1),
                              NativeRange(0x2000, DOWN, 41, 2),
                              NativeRange(0x20000, PLANE + RECEIPTS, 41, 3))
    addresses = (c.c_uint64 * 3)()
    assert binding.mock_args(ranges, addresses) == 0 and list(addresses) == [0x1000, 0x2000, 0x20000]
    failures = [(0, "address", 0x1001), (2, "address", 0x2100), (0, "address", (1 << 64) - 64),
                (2, "bytes", PLANE), (2, "owner", 42), (1, "id", 1), (1, "id", 0)]
    for index, name, value in failures:
        old = getattr(ranges[index], name)
        setattr(ranges[index], name, value)
        addresses[:] = (7, 7, 7)
        assert binding.mock_args(ranges, addresses) == -1 and list(addresses) == [7, 7, 7]
        setattr(ranges[index], name, old)

    return {
        "scope": "new merge kernel compiled for host with mock DMA; no device dispatch",
        "gfx_native_down": {"sha256": sha(raw), "words": len(raw) // 4, "ordered_ids": ids},
        "scores": {"sha256": sha(scores_bytes), "source": "GL2T2 synthetic; absent in GFX capture"},
        "merged": {"sha256": sha(expected), "exact_words_per_layout": WIDTH,
                   "layouts": permutations, "matches_gl2t2_synthetic_oracle": True},
        "mock_gm": {"read_route": 2048, "read_down": 65536, "write_output": 8192, "write_receipts": 1024},
        "fp32_controls": ["slot order", "multiply-add contraction", "signed zero"],
        "rejections": {"malformed_gm_routes": len(bad_routes), "nonfinite_fp32_paths": 3,
                       "completion": 5, "host_route": 3, "range_bindings": len(failures)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("capture_evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.library, args.capture_evidence), indent=2))
