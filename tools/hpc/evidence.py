# SPDX-License-Identifier: Apache-2.0
"""Closed per-image and per-operation contracts for the published KL1 ledgers."""

from hashlib import sha256
import json
from math import isfinite
import re


FOUR = {
    "k2rt_multi17_four_pack": "ec7542614f05e884f126f6dc0df881da89e9ff3635bdda6de804e8e0b8f11113",
    "k2rt_multi17_four_product": "72e1841ce9d1d421c817a3472a9d844ca435c3f90332c9e8d7bd52f592613eca",
}
PAIR = {
    "k2rt_multi17_three_pack": "aa18ca9dd79da3501429d3ba62dd44055b6fe599b4da398cd47a89c5ad22481c",
    "k2rt_multi17_three_product": "7fdc3a5f299ac8b815750cdeaebffef8519fe6ee0ac205990dea2781f2fe8ca0",
}
EW = {"k2rt_hpc_four_ew_product": "7426e8a6a2841bd829f5232da2bb830a6d14c3445c991823f8172073c375cd6e"}
EXACT = {"k2rt_hpc_exact_pack": "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97"}
STREAM = {
    "k2rt_stream16_pack": "ab449b62ad617ba55774ae3ca2431c134b2b0fd7a3488b0371cdeb3c9ba661ce",
    "k2rt_stream16_product": "f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1",
}
PAGED = {
    "baseline": "3da608fe84a912d6418e3cdd171d2154b0565c9eab73d5727792c4bf82ef9b7f",
    "split": "f3a34d3a1553a4ccd57f02ceba83e85666df5d1233934cd07ecc4e5e3d8de9a3",
    "merge": "2b97ef1549283195683f12cb7158cdea1d1849f437982420152b84cf4972fdd2",
}
WIDE = {
    "base": "dd2e3068a21b9abba059e4aa63ae865fc0bf6eb0a196abb28b63db82856dc233",
    "split": "6c15ac3212e1fe21b5e9543989aba30eecf51fd551087db6516016bdac6d36ac",
    "merge": "76fc237b4e6f13a22e549d5936e338e8b34db299f7b468aa19fa5d67bab9edb8",
}
RMS = {
    "partial": "ab3d6024ec7fbd9a5334b57519d75be7544dd3d5845ff7a9a0ac651656b10c40",
    "encode": "49b1e47f6fc3fe987d6ce85de113e9336477c952b17867dc3d141229c3952df7",
    "rms": "71437a28bb4aca4e495e2f5f865795ac78f760fc68c39d71126437b1900ab38e",
    "pack": STREAM["k2rt_stream16_pack"],
}
SHAPES = {"q": [4, 2048, 64, 2048], "down": [4, 2048, 192, 2176], "hold": [4, 2432, 128, 2688],
          "kv": [4, 512, 64, 512], "downc": [4, 2048, 192, 2048], "realup": [4, 6144, 64, 6144],
          "realgate": [4, 6144, 64, 6144], "realq": [4, 2048, 64, 2048],
          "realdown": [4, 2048, 192, 2048]}


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def canonical(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(body.encode("ascii")).hexdigest()


def ishash(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def numbers(xs, count, high):
    require(len(xs) == count and all(type(x) in (float, int) and isfinite(x) and 0 <= x <= high for x in xs),
            "numeric coverage or range")


def telemetry(c):
    # The frozen controller already computed hbm_bytes = hbm_pages * page_bytes.
    # The replay consumes those bytes without another conversion.
    trace = c["hbm_trace"]
    require(trace and trace[0][0] == 0, "missing initial HBM sample")
    last = -1
    for ns, first, second in trace:
        require(type(ns) is int and ns > last, "sample order")
        last = ns
        for size in (first, second):
            require(type(size) is int and 0 <= size <= 64512 * 131072 and size % 131072 == 0, "HBM bytes")
    require(c["sampled_hbm_bytes"] == [max(row[p] for row in trace) for p in (1, 2)], "sampled HBM maximum")


def operation(c, arms, images, counts, extra, readbacks):
    require(c["images"] == images, "image catalog mismatch")
    require(c["arms"] == arms and c["commands"] == counts and c["setup_launches"] == extra, "wrong command graph")
    require(c["readbacks"] == readbacks, "incomplete protected readback")
    require(c["id"].startswith(c["window"] + "/") and c["id"].endswith("-pd" + str(c["pd"])), "case identity")


def matrix(c, group):
    kind = c["kind"]
    require(kind in SHAPES and c["shape"] == SHAPES[kind], "uncalibrated geometry")
    m, n, g, _ = c["shape"]
    require(c["weights_bytes"] == 34 * n * g and c["arena_bytes"] >= c["weights_bytes"], "matrix storage")
    require(ishash(c["source_weight_sha256"]) and ishash(c["input_sha256"])
            and set(c["outputs"]) == {"ordered"} and ishash(c["outputs"]["ordered"]), "projection inputs or result")
    numbers(c["relative_l2"], m, 0.001)
    numbers(c["max_abs"], m, float("inf"))
    scratch = ((g - 1) * 16 + 32) * 32 + 4 * (g // 32) * 64
    if c["window"].startswith("ew"):
        product = c["window"].startswith("ewprod")
        require(c["product_only"] is product and c["scratch_bytes"] == scratch, "EW boundary")
        operation(c, ["four", "ew"], {**FOUR, **EW}, [1, 1] if product else [2, 2], int(product), len(c["trials"]))
    else:
        require(c["product_only"] is False and c["scratch_bytes"] == {"two": scratch + 1024, "four": scratch},
                "four-row scratch")
        images = {**PAIR, **FOUR}
        if group == "match17":
            require(kind in ("kv", "realq", "realgate", "realup", "realdown") and c["shape"][3] == n,
                    "unmatched W17 projection")
            del images["k2rt_multi17_four_pack"]
            images.update(EXACT)
        operation(c, ["two", "four"], images, [4, 2], 0, len(c["trials"]))


def exact(c):
    spec = c["spec"]
    m, g, shift = spec["scalars"]
    require(m in (1, 4) and g in (64, 128, 192) and 0 <= shift <= 5 and (m * (g // 32) << shift) <= 64,
            "bad activation shape")
    require(c["activation_bytes"] == [m * g * 128, ((g - 1) * 4 * m + 32) * 32, m * (g // 32) * 64],
            "activation ABI")
    require(ishash(spec["x_sha256"]) and len(spec["pack_sha256"]) == 2 and all(map(ishash, spec["pack_sha256"])),
            "activation hashes")
    expected = list(spec["pack_sha256"])
    joint = "product" in spec
    if joint:
        p = spec["product"]
        shifts = {1: {64: 5, 128: 3, 192: 3}, 4: {64: 3, 128: 2, 192: 1}}
        shapes = {(1, 2048, 64, 2048), (1, 2048, 192, 2048), (1, 2432, 128, 2432)}
        shapes.update(tuple(s) for s in SHAPES.values())
        require(all(type(x) is int for x in (m, g, shift, p["n"], p["pitch"], *p["shape"]))
                and p["shape"] == [m, p["n"], g, p["pitch"]] and tuple(p["shape"]) in shapes
                and shift == shifts[m][g], "uncalibrated joint product")
        require(ishash(p["weight_sha256"]) and set(p["sha256"]) == {"w", "s", "y"}
                and all(map(ishash, p["sha256"].values())), "joint tensors")
        numbers(c["relative_l2"], m, 0.001)
        require(c["relative_l2"] == p["relative_l2"], "product accuracy")
        expected.append(p["sha256"]["y"])
    require(c["outputs"] == {"ordered": expected}, "activation or product output")
    kernels = STREAM if m == 1 else FOUR
    images = {**EXACT, **{k: h for k, h in kernels.items() if joint or k.endswith("_pack")}}
    require(c["mode"] == ("pack+product+wait" if joint else "pack+wait"), "activation timing boundary")
    operation(c, ["integer", "parallel" if shift else "native"], images, [1 + joint] * 2, 0,
              len(c["trials"]) * len(expected))


def vector(c):
    require(ishash(c["proof"]) and c["sample"] and c["inputs"], "missing vector identities")
    out = c["outputs"]
    require(set(out) == {"A", "B"}, "vector outputs")
    if c["window"].startswith("rms"):
        require(c["shape"] == [1, 2048] and c["matching_codes"] and
                all(out["A"][k] == out["B"][k] for k in ("metadata", "codes")), "RMS storage")
        for k in ("ordered", "parallel"):
            numbers([c["reference"][k][s]["relative_l2"] for s in ("norm", "encoded")], 2, 0.001)
        for k in ("A", "B"):
            require(len(out[k]) == 3 and all(map(ishash, out[k].values())), "RMS readback")
        operation(c, ["A", "B"], RMS, [2, 2], 0, len(c["trials"]) * 3)
        return
    wide = c["window"].startswith("wide")
    q, h, kv, k, pages, layout = c["shape"]
    require(q == len(c["visible"]) and h % kv == 0 and pages * 16 >= k and layout in (0, 1)
            and all(0 <= length <= k for length in c["visible"]), "page metadata")
    require(ishash(c["reference"]) and len(c["inputs"]) == 4 and all(map(ishash, c["inputs"]))
            and all(map(ishash, out.values())), "attention hashes")
    require(c["splits"] in (4, 8, 16) and
            c["scratch_bytes"] == q * ((h + 3) // 4) * 4 * c["splits"] * (576 if wide else 192), "scratch size")
    numbers(c["relative_l2"], 2, 0.001)
    numbers(c["max_abs"], 2, 3e-5)
    operation(c, ["A", "B"], WIDE if wide else PAGED, [1, 2], 0, len(c["trials"]) + 2)


def many(c):
    many_images = {
        "split": "49c6b702473a65a1253222caaaa26e206fc4ab0e61fb0739b15f3454efc7b460",
        "merge": "b97082a6ff9c6aadd3428f724fbcaa00d5f1415a6cafa0da54fbd78ac204a1ac",
    }
    cases = {"one": (1, 1824), "hold-one": (1, 1863), "four": (4, 1823), "hold-four": (4, 1864)}
    h, visible = cases[c["sample"]]
    require(c["shape"] == [1, h, 1, 2048, 135, 1] and c["visible"] == [visible], "D128 capture geometry")
    require(len(c["inputs"]) == 4 and all(map(ishash, c["inputs"])) and ishash(c["reference"])
            and set(c["outputs"]) == {"A", "B"} and all(map(ishash, c["outputs"].values())), "D128 tensors")
    require(set(c["state_sha256"]) == set(c["scratch_bytes"]) and all(map(ishash, c["state_sha256"].values())),
            "D128 state readback")
    numbers(c["relative_l2"], 2, 0.001)
    numbers(c["max_abs"], 2, 3e-5)

    def counts(live, empty=0):
        return {"live": live, "empty": empty, "invalid": 0}

    if c["window"].startswith("h2h"):
        a, b = (8, 64) if h == 1 else (4, 16)
        require(c["splits"] == {"A": a, "B": b} and set(c["proof"]) == {"A", "B"}
                and all(map(ishash, c["proof"].values())), "D128 split proof")
        require(c["states"] == {"A": counts(h * a, (4 - h) * a), "B": counts(h * b)}
                and c["scratch_bytes"] == {"scratch-A.bin": 4 * a * 576, "scratch-B.bin": h * b * 576},
                "D128 two-stage comparison layout")
        images = {"A": {s: WIDE[s] for s in ("split", "merge")}, "B": many_images}
        operation(c, ["A", "B"], images, [2, 2], 0, len(c["trials"]) + 3)
    else:
        s = c["splits"]
        require(s in (16, 32, 64) and ishash(c["proof"]) and c["states"] == counts(h * s)
                and c["scratch_bytes"] == {"scratch.bin": h * s * 576}, "D128 sweep layout")
        operation(c, ["A", "B"], dict(many_images, base=WIDE["base"]), [1, 2], 0, len(c["trials"]) + 2)


def dense(c, *, prefill=False):
    m, n, g, p = c["shape"]
    require(all(type(t) is int for t in c["shape"]), "integer dense geometry")
    if prefill:
        require(c["sample"] in ("kv", "realq", "realgate", "realup", "realdown")
                and [4, n, g, p] == SHAPES[c["sample"]] and m == 28 and p == n
                and c["id"] == f'{c["window"]}/prefill-{c["sample"]}-pd{c["pd"]}', "contiguous projection")
        require(c["encoder"] == ("simd" if g == 64 else "exact"), "four-row encoder selection")
        numbers(c["max_abs"], m, 1e30)
        cert = c["certificates"]
        require(set(cert) == {"corpus", "product", "pack", "t4", "simd", "four"} and all(map(ishash, cert.values()))
                and cert["product"] == c["proof"] and cert["pack"] == c["pack_proof"], "prefill calibration")
        require(c["window"].startswith("prefill") and c["warmup"] is True and c["pairs"] in (6, 24),
                "prefill schedule")
        require({a: len(buffers) for a, buffers in c["verified"].items()}
                == {"four": 21 if g == 64 else 14, "dense": 3}
                and all(ishash(h) for a in c["verified"].values() for h in a), "missing intermediate")
        require(c["verified"]["dense"] == [c["tensors"][k] for k in ("a", "meta", "partial")],
                "intermediate mismatch")
    else:
        require(m == 28 and n == 2048 and (g, p) in ((64, 2048), (192, 2176)), "dense projection geometry")
    require(ishash(c["input_sha256"]) and ishash(c["source_weight_sha256"]) and ishash(c["proof"]),
            "dense fixture identity")
    numbers(c["relative_l2"], m, 0.001)
    packed = prefill or c["window"].startswith("densefull")
    extra = 2 if packed else 1
    t = c["tensors"]
    require(c["product_only"] is (not packed) and len(c["auxiliary"]) == extra
            and all(map(ishash, c["auxiliary"].values())), "dense intermediate outputs")
    require(set(t) == {"a", "meta", "w", "s", "partial", "expected"} | ({"x"} if packed else set())
            and all(map(ishash, t.values())) and c["outputs"] == {"ordered": t["expected"]}, "dense result")
    units = g // 32
    storage = dict(useful_ops=2*m*n*g*32, physical_rows=128, groups_per_pipeline_unit=4,
                   slices=units, mac_commands=n//32*g, repeated_four_mac_commands=7*n//32*g,
                   weight_scale_bytes_once=34*n*g, repeated_four_weight_scale_bytes=7*34*n*g,
                   activation_bytes=128*(32*g+64), meta_bytes=64*m*units, partial_write_bytes=units*128*n*4,
                   partial_live_read_bytes=units*m*3*n*4, pitched_output_bytes=((m-1)*p+n)*4)
    require(c["layout"] == storage, "dense logical bytes")
    images = {"k2rt_multi17_four_product": FOUR["k2rt_multi17_four_product"],
              "k2rt_hpc_dense_product": "d348646847382233c525ea7c1a0f63dd14bb50e9ba15116a712f779bc221c790",
              "k2rt_hpc_dense_finish": "4a7fd865f842ecc433623c6a2333896a58b957d27510667fc56668dcebea9002"}
    commands = [14, 3] if packed else [7, 2]
    if packed:
        require(ishash(c["pack_proof"]) and t["x"] == c["input_sha256"], "dense pack proof")
        if prefill and g == 64:
            images["k2rt_hpc_simd_peak"] = "8d40d0f1a57fed28a53000444b5fb515bd72f90ee29eaad9ef000434c3209722"
            images["k2rt_hpc_simd_pack"] = "df0bab15ac9d7902e36f3ae03affc559c9ff8e90e8f914cbe82ad51d09853b3b"
            commands = [21, 3]
        else:
            images.update(EXACT)
        images["k2rt_hpc_dense_pack28"] = "976628c9ddb10df86ed1a4fb22de0558f282c189534dcebc28fe9b3f5aadd377"
    else:
        require(c["pack_proof"] is None and list(c["auxiliary"].values()) == [t["partial"]], "partial product")
    operation(c, ["four", "dense"], images, commands, 0, len(c["trials"]) + extra)


def validate(doc):
    require(doc["schema"] == "k2rt.hpc.pairs.v2" and set(doc) == {"schema", "group", "windows", "cases"}, "schema")
    require(doc["cases"] and {c["window"] for c in doc["cases"]} == set(doc["windows"]), "case inventory")
    for hashes in doc["windows"].values():
        require(set(hashes) == {"receipt_sha256", "manifest_sha256", "window_sha256"} and all(map(ishash, hashes.values())),
                "private receipt keys")
    for c in doc["cases"]:
        telemetry(c)
        require(c["stage"] == ("confirm" if "confirm" in c["window"] else "screen"), "stage mismatch")
        if doc["group"] in ("four", "match17"):
            matrix(c, doc["group"])
        elif doc["group"] == "exact":
            exact(c)
        elif doc["group"] == "vector":
            vector(c)
        elif doc["group"] == "many":
            many(c)
        elif doc["group"] == "dense":
            dense(c)
        elif doc["group"] == "prefill":
            dense(c, prefill=True)
        else:
            raise ValueError("unregistered evidence group")
