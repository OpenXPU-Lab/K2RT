# SPDX-License-Identifier: Apache-2.0
"""Offline replay of interleaved multi-arm resident component experiments."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from .evidence import EXACT, WIDE, RMS, canonical, ishash, numbers, require, telemetry
from .replay import interval

PUBLISHED = {
    "transfer": "ae200cd203d914960decda283960ce223335bcbbc9902e6baf8448f3a3425e34",
    "dot": "9420c9e643968c294a3aff9477a58b5296e745d2617431abf5b0dcbe9a17f8b7",
    "rmspeak": "fa60591868fd23093c60fd767ea95d4a04bd00f2a235fce5909adbfa7728bc26",
}
PEAK = "8d40d0f1a57fed28a53000444b5fb515bd72f90ee29eaad9ef000434c3209722"
SCALAR = "34c14b7426800266892b69f465d20324a7a6e4b4c0037a877a9c7f4c0ecaf5ae"
SIMD = "df0bab15ac9d7902e36f3ae03affc559c9ff8e90e8f914cbe82ad51d09853b3b"
PACK = EXACT["k2rt_hpc_exact_pack"]
TILE = "9c04666b2464ade49ddccec0db8ef6a87f4e39c0a385ea16e8b40addabfe943e"
MERGE = "b97082a6ff9c6aadd3428f724fbcaa00d5f1415a6cafa0da54fbd78ac204a1ac"
IMAGES = {
    "simd": dict(peak=PEAK, scalar=SCALAR, simd=SIMD, old=PACK),
    "tile": dict(scalar="25abd17e45ba50823adf5adcd08417863622fa784c73cb58f9b7675e2115ee74",
                 simd=TILE, original="49c6b702473a65a1253222caaaa26e206fc4ab0e61fb0739b15f3454efc7b460",
                 merge=MERGE),
    "dot": {"dot": "ea467eca4f188f073ce8b09e630eba3da9b53c0a5d9fdd40c610d53839674b33",
            "dot8": "274909ddc6ad7da7c3cda2061f0fcb4d6d3c762e7ac791f7bcd987c3c9c94084",
            "merge": "8099cd4f708e4897bfb6ca1513b3127dfc1349acfcdebcc9182824b89f00b081",
            "old-merge": MERGE, "tile": TILE},
    "rmspeak": {"rms": RMS["rms"], "exact": PACK, "old-partial": RMS["partial"], "old-encode": RMS["encode"],
                "new-partial": "86837bb0d34caa8a8100ca3bd62de01b5ab5aa170f86e3ff17d7e236047e1ddb",
                "new-encode": "39f5aa22510dded8f2f1607ff62f096582908f596fe8910ee28414b73ece6cbc",
                "peak": PEAK, "scalar": SCALAR, "simd": SIMD},
}


def check_equivalent(out, arms, keys):
    for field in keys:
        require(len({out[arm][field] for arm in arms if arm in out}) <= 1, "changed " + field)


def check_outputs(c):
    kind, out = c["kind"], c["outputs"]
    require(c["images"] == IMAGES[kind] and ishash(c["proof"]), "executable or proof")
    require(type(c["pd"]) is int and c["pd"] in (0, 1) and c["id"].endswith("-pd" + str(c["pd"]))
            and c["id"].startswith(c["window"] + "/"),
            "owner/run id")
    require(all(type(v) is int for v in c["shape"]) and type(c["shift"]) is int, "noninteger geometry")
    require(all(type(v) is int for v in c["commands"].values()), "noninteger command count")
    require(len(out) >= 2 and set(out) == set(c["first"]) == set(c["commands"]), "arm inventory")
    require(all(o and all(map(ishash, o.values())) for o in out.values()), "intermediate digests")
    if kind == "simd":
        require(c["shape"][1] == {"q-0": 64, "q-16": 64, "down-0": 192, "down-20": 192,
                                  "hold-0": 128}.get(c["sample"]), "mismatched input")
        require(ishash(c["inputs"]) and c["shape"] in ([1, 64, 3, 5], [4, 64, 2, 3], [1, 192, 3, 3],
                [4, 192, 1, 1], [1, 128, 3, 3], [4, 128, 2, 2]), "activation geometry")
        require(c["shift"] == c["shape"][-1] and c["commands"] == {"A": 1, "B": 2, "C": 2}, "encoder control")
        for arm in out:
            require(set(out[arm]) == ({"codes", "meta"} if arm == "A" else {"peak", "codes", "meta"}), "pack bytes")
        check_equivalent(out, "ABC", ("codes", "meta"))
        check_equivalent(out, "BC", ("peak",))
    elif kind in ("tile", "dot"):
        h, v = {"one": (1, 1824), "hold-one": (1, 1863), "four": (4, 1823), "hold-four": (4, 1864)}[c["sample"]]
        require(c["shape"] == [1, h, 1, 2048, 135, 1] and c["visible"] == [v] and c["shift"] == (6 if h == 1 else 4),
                "attention geometry")
        require(len(c["inputs"]) == 4 and all(map(ishash, c["inputs"])) and ishash(c["reference"]), "attention inputs")
        require(set(out) == set("ABC" if kind == "tile" else "ABCDEF") and set(c["accuracy"]) == set(out),
                "attention variants")
        for arm in out:
            require(c["commands"][arm] == 2 and set(out[arm]) == {"scratch", "output"}, "attention graph")
            record = c["accuracy"][arm]
            numbers(record["per_head_relative_l2"], h, .001)
            numbers([record["max_abs"]], 1, 3e-5)
            require(record["max_relative_l2"] == max(record["per_head_relative_l2"])
                    and record["invalid_heads"] == 0 and record["masked_heads"] == 4 - h, "attention accuracy")
        check_equivalent(out, "ABCD", ("scratch", "output"))
        check_equivalent(out, "EF", ("scratch", "output"))
    elif kind == "rmspeak":
        require(c["shape"] == [1, 2048] and len(c["inputs"]) == 2 and all(map(ishash, c["inputs"]))
                and c["shift"] in (3, 4, 5) and len(c["peak_states"]) == 2
                and set(c["peak_states"]) <= {"certified", "fallback"}, "RMS inputs")
        require(set(out) == set("ABCDE") or (c["stage"] == "screen" and set(out) == set("CDE")),
                "RMS variants")
        require(c["sample"] in ("prefill-0", "prefill-7", "prefill-16", "holdout", "decode",
                                "gen-boundary", "gen-safe"), "unknown RMS scenario")
        require(c["peak_states"] == (["fallback", "certified"] if c["sample"] == "gen-boundary"
                                      else ["certified", "certified"]), "RMS branch coverage")
        for arm in out:
            fields = {"codes", "metadata", "norm" if arm in "ABC" else "stats"}
            if arm in "BC":
                fields.add("peaks")
            require(arm in "ABCDE" and set(out[arm]) == fields and c["commands"][arm] == (3 if arm in "BC" else 2),
                    "RMS graph")
        check_equivalent(out, "ABC", ("norm", "codes", "metadata"))
        check_equivalent(out, "BC", ("peaks",))
        check_equivalent(out, "DE", ("codes", "metadata"))
        check_equivalent(out, "ABCDE", ("metadata",))
        require(type(c["unlike"]) is int and c["unlike"] == (2 if c["sample"] == "gen-safe" else 0)
                and bool(c["unlike"]) == (out["C"]["codes"] != out["E"]["codes"]), "RMS byte difference")
        if c["unlike"] == 0:
            check_equivalent(out, "ABCDE", ("codes",))
        for key in ("ordered", "parallel"):
            numbers([c["accuracy"][key]["relative_l2"]], 1, .001)
    else:
        raise ValueError("unreviewed round experiment")


def measure(c):
    check_outputs(c)
    telemetry(c)
    order, count = c["first"], c["rounds"]
    require(type(count) is int and count >= 4 and count % 2 == 0 and len(order) == len(set(order)),
            "invalid rounds or order")
    require(c["stage"] == ("confirm" if "confirm" in c["window"] else "screen")
            and (c["stage"] == "screen" or count >= 20), "stage")
    require(c["readbacks"] == (count + 1) * sum(len(v) for v in c["outputs"].values()), "missing tensor readback")
    require(c["waits"] == len(c["trials"]) and c["transfer_bytes_in_trials"] == 0, "resident boundary")
    require(len(c["trials"]) == (count + 1) * len(order), "round count")
    start, launches, samples = 0, 0, []
    for index in range(count + 1):
        expected = order if not index or index % 2 else order[::-1]
        row = {}
        for arm, trial in zip(expected, c["trials"][index*len(order):(index+1)*len(order)], strict=True):
            seq, label, t, duration, issue, wait = trial
            require(index == seq and arm == label and all(type(v) is int for v in (seq, t, duration, issue, wait))
                    and t >= start and duration >= issue + wait > 0 and min(issue, wait) >= 0, "timing order")
            start = t + duration
            launches += c["commands"][label]
            row[label] = duration
        if index:
            samples.append(row)
    require(len(c["queues"]) == 2, "missing domain")
    for pd, queues in enumerate(c["queues"]):
        require(len(queues) == 8 and all(type(t) is int and t >= 0 for t in queues)
                and sum(queues) == (launches if pd == c["pd"] else 0), "physical counts")
    estimates = {}
    for a, b in combinations(sorted(order), 2):
        forward = [seq[a]/seq[b] for seq in samples if list(seq).index(a) < list(seq).index(b)]
        reverse = [seq[a]/seq[b] for seq in samples if list(seq).index(a) > list(seq).index(b)]
        entry = dict(forward=median(forward), reverse=median(reverse), ratio=median(forward+reverse))
        if c["stage"] == "confirm":
            entry["ci95"] = interval(forward, reverse)
            entry["positive"] = entry["ci95"][0] > 1 and min(entry["forward"], entry["reverse"]) > 1
        else:
            entry["screened"] = min(entry["forward"], entry["reverse"]) > 1.05
        estimates[a+b] = entry
    return dict(id=c["id"], count=count, ns={k: median(t[k] for t in samples) for k in sorted(order)}, ratios=estimates)


def analyze(doc):
    groups = {"transfer": {"simd", "tile"}, "dot": {"dot"}, "rmspeak": {"rmspeak"}}
    require(groups.get(doc["group"]) == {c["kind"] for c in doc["cases"]}, "mismatched round group")
    require(doc["schema"] == "k2rt.hpc.rounds.v1" and doc["cases"] and
            {c["window"] for c in doc["cases"]} == set(doc["windows"]), "incomplete windows")
    require(len({c["id"] for c in doc["cases"]}) == len(doc["cases"]), "repeated process id")
    for value in doc["windows"].values():
        require(set(value) == {"receipt_sha256", "manifest_sha256", "window_sha256"} and all(map(ishash, value.values())),
                "receipt identities")
    return [measure(c) for c in doc["cases"]]


def replay(doc):
    try:
        require(PUBLISHED.get(doc["group"]) == canonical(doc), "unregistered or incomplete round ledger")
        return analyze(doc)
    except (TypeError, IndexError, KeyError, AttributeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("malformed round ledger") from exc


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("ledger", nargs="+", type=Path)
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    for path in args.ledger:
        results = replay(json.loads(path.read_bytes()))
        if args.json:
            print(json.dumps(results, allow_nan=False))
        else:
            print(path.name, "median microseconds and paired median ratios")
            for row in results:
                ns = " ".join(f"{k} {v/1000:.2f}" for k, v in row["ns"].items())
                ratios = " ".join(f"{k} {v['ratio']:.3f}" for k, v in row["ratios"].items())
                print(f"{row['id']} {row['count']} rounds  {ns}    {ratios}")
