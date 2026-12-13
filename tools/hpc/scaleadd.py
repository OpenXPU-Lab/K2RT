# SPDX-License-Identifier: Apache-2.0
"""Separate arithmetic witnesses, matched partial products, and FP32 projection timings."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from .evidence import SHAPES, FOUR, EXACT, canonical, require, ishash, numbers, operation, telemetry
from .replay import measure
from .rounds import PEAK, SIMD


PUBLISHED = {
    "scaleadd": "4a57090b6b2d2330f46580f028fc0d8a659ced79aa27669e0ebabee9490d6518",
    "scaleall": "ca89d9303b3a434b8af892ab80171f371ce773ffed048e28070b8fea76f9d50a",
}
SDNN = "k2rt_hpc_dense_product"
UPDATE = "k2rt_hpc_dense_scaleadd_product"
FINISH = "k2rt_hpc_dense_finish"
PACK = "k2rt_hpc_dense_pack28"
T4 = "k2rt_multi17_four_product"
OLD = "d348646847382233c525ea7c1a0f63dd14bb50e9ba15116a712f779bc221c790"
NEW = "25ba30990495df1b21a2518b5ecfe085afd8f81c62b460cc96a3413bd9e6eb13"
CLOSE = "4a7fd865f842ecc433623c6a2333896a58b957d27510667fc56668dcebea9002"
ENCODE = "976628c9ddb10df86ed1a4fb22de0558f282c189534dcebc28fe9b3f5aadd377"
PROBE = "f2c499699cf62e9c33323d46029bd3e8ee1ee410cf5654d5308ed26aec479375"
LABELS = ("kv", "realq", "realgate", "realup", "realdown")


def validate_probes(probes):
    require(len(probes) == 4 and {(w["pd"], w["rows"]) for w in probes}
            == {(p, r) for p in range(2) for r in (32, 128)}, "rounding coverage")
    for w in probes:
        pd, rows = w["pd"], w["rows"]
        telemetry(w)
        require(type(pd) is int and type(rows) is int and w["image"] == PROBE and w["readbacks"] == 2
                and w["id"] == f"ewfmadiag01/ew-fma-{rows}-pd{pd}" and ishash(w["proof"]), "rounding probe")
        require(w["distinct"] == {32: 503, 128: 2016}[rows] and w["separate"] != w["fused"]
                and ishash(w["separate"]) and ishash(w["fused"]), "probe is not discriminating")
        require(w["outputs"] == [w["separate"]] * 2 and w["mismatch"] == [[0, w["distinct"]]] * 2,
                "unexpected EW rounding behavior")
        require(len(w["queues"]) == 2 and all(len(q) == 8 and sum(q) == (2 if i == pd else 0)
                and all(type(x) is int and x >= 0 for x in q) for i, q in enumerate(w["queues"])), "probe launches")


def validate_case(c):
    telemetry(c)
    label, pd, stage = c["sample"], c["pd"], c["path"]
    require(type(pd) is int and pd in (0, 1) and label in LABELS, "projection or domain")
    require(c["stage"] == ("confirm" if "confirm" in c["window"] else "screen")
            and c["pairs"] == (24 if c["stage"] == "confirm" else 6) and c["warmup"] is True, "study design")
    require(c["first"] == ("BA" if c["stage"] == "confirm" else "AB"), "initial arm")
    require(all(type(x) is int for x in c["shape"]) and c["shape"] == [28, *SHAPES[label][1:]],
            "unsupported M28 projection")
    _, n, g, p = c["shape"]
    require(n == p and c["ws_bytes"] == 34*n*g and c["partial_bytes"] == g//32*128*n*4, "logical spans")
    numbers(c["relative_l2"], 28, .001)
    numbers(c["max_abs"], 28, 1e30)
    t = c["tensors"]
    require(set(t) == {"x", "a", "w", "s", "meta", "partial", "expected"} and all(map(ishash, t.values()))
            and all(ishash(c[k]) for k in ("original_q8_0", "certificate", "corpus")), "input identity")
    require(c["partial"] == t["partial"] and len(c["archives"]) == 2 and all(map(ishash, c["archives"])),
            "missing auxiliary verification")
    require(c["checked"] == len(c["trials"]), "output coverage")
    images = {SDNN: OLD, UPDATE: NEW}
    output = t["expected"]
    if stage == "product":
        require(label in ("realq", "realdown"), "product diagnostic geometry")
        output = sha256(b"\xa5" * (28*n*4)).hexdigest()
    else:
        images[FINISH] = CLOSE
    require(c["output"] == output, "output check")
    if stage in ("product", "prepacked"):
        require(c["id"] == f'{c["window"]}/dense-scaleadd-{label}-pd{pd}'
                and c["intermediates"] == [[t["partial"]], [t["partial"]]], "prepacked readbacks")
        counts = [1, 1] if stage == "product" else [2, 2]
        arms = ["current", "scaleadd"]
    else:
        require(stage in ("four", "dense") and c["id"] == f'{c["window"]}/scaleall-{stage}-{label}-pd{pd}',
                "full interval identity")
        images[PACK] = ENCODE
        base, new = c["intermediates"]
        require(new == [t[k] for k in ("a", "meta", "partial")], "M28 verification")
        arms = [stage, "scaleadd"]
        if stage == "dense":
            require(base == new, "M28 control differs")
            counts = [3, 3]
        else:
            del images[SDNN]
            images[T4] = FOUR[T4]
            if g == 64:
                images.update(k2rt_hpc_simd_peak=PEAK, k2rt_hpc_simd_pack=SIMD)
            else:
                images.update(EXACT)
            counts = [21 if g == 64 else 14, 3]
            require(len(base) == counts[0] and all(map(ishash, base)), "T4 pack verification")
    operation(c, arms, images, counts, 0, len(c["trials"]) + 2)


def analyze(doc):
    require(doc["schema"] == "k2rt.hpc.scaleadd.v1" and doc["cases"], "scale-add study")
    require(set(doc["windows"]) == {c["window"] for c in doc["cases"]} | {"ewfmadiag01"}, "window inventory")
    for hashes in doc["windows"].values():
        require(set(hashes) == {"receipt_sha256", "manifest_sha256", "window_sha256"}
                and all(map(ishash, hashes.values())), "receipts")
    validate_probes(doc["probes"])
    paths = ("product", "prepacked") if doc["group"] == "scaleadd" else ("four", "dense")
    require(doc["group"] in ("scaleadd", "scaleall"), "study group")
    wanted = {(path, label, pd, step) for path in paths
              for label in (("realq", "realdown") if path == "product" else LABELS)
              for step, pd in (("screen", 0), ("confirm", 0), ("confirm", 1))}
    rows, corpus = [], {}
    for c in doc["cases"]:
        validate_case(c)
        key = c["path"], c["sample"], c["pd"], c["stage"]
        require(key in wanted, "repeated or unexpected row")
        wanted.remove(key)
        identity = [c[k] for k in ("original_q8_0", "tensors", "relative_l2", "max_abs", "corpus")]
        require(corpus.setdefault(c["sample"], identity) == identity, "changed calibration")
        rows.append(dict(path=c["path"], **measure(c)))
    require(not wanted, "incomplete suite")
    return rows


def replay(doc):
    try:
        require(PUBLISHED.get(doc["group"]) == canonical(doc), "unregistered or incomplete study")
        return analyze(doc)
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed study") from exc


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    for filename in args.files:
        results = replay(json.loads(filename.read_bytes()))
        if args.json:
            print(json.dumps(results, allow_nan=False))
        else:
            print(filename.name, "path, arm medians in us, paired ratio, 95% interval if confirmed")
            for r in results:
                print(r["id"], r["path"], *(round(r[k]/1000, 2) for k in ("a_ns", "b_ns")),
                      round(r["ratio"], 4), r.get("ci95", "screen"))
