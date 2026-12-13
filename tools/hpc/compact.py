# SPDX-License-Identifier: Apache-2.0
"""Replay protected M28 compact-slice diagnostics and resident FP32 timings."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from .evidence import canonical, ishash, numbers, require, telemetry
from .replay import measure, trial_order


PUBLISHED = "cd38d133241725187e1d39146d848d4ca889e2639cd8e2ee20a8c2c9f0368171"
CONTROL = "9116266b1318b704a6cd69fe05ccb4d19ca5f8a9"
IMAGES = {
    "k2rt_hpc_dense_scaleadd_product": "25ba30990495df1b21a2518b5ecfe085afd8f81c62b460cc96a3413bd9e6eb13",
    "k2rt_hpc_dense_finish": "4a7fd865f842ecc433623c6a2333896a58b957d27510667fc56668dcebea9002",
    "k2rt_hpc_dense_compact_scaleadd_product": "7185657a3375796964d60357ea308fb8b3fc6a916024aca68e8970ea0434bb88",
    "k2rt_hpc_dense_compact_finish": "68b5501f0b4293bda10a52d1b55b66e57d7b35631794776e18cf73173b87313d",
}
PACKS = {
    "k2rt_hpc_dense_pack28": "976628c9ddb10df86ed1a4fb22de0558f282c189534dcebc28fe9b3f5aadd377",
    "k2rt_hpc_dense_compact_pack": "98fe4557faa3609d7cdb60789fe0e4de25720c557f8a3bc49878cf56c07d3981",
}
CERTIFICATES = {
    "scaleadd": "b3b271504702a042b73074bbc5f20f53e26755d249b441123037f09017657bbe",
    "compact": "c00e31516084306e8a1593bebcef9a1d79fcd4ad46d5c1574dcabbe2d43ab271",
    "compact_pack": "76f151cbb908bd3485a612ae5747c3c543e67c85a5890e37e654b122ad56584a",
}
SHAPES = {
    "kv": (28, 512, 64, 512), "q": (28, 2048, 64, 2048), "gate": (28, 6144, 64, 6144),
    "up": (28, 6144, 64, 6144), "down": (28, 2048, 192, 2048),
    "q128": (28, 128, 64, 256), "zero": (28, 128, 64, 256),
}
REAL = ("kv", "q", "down", "gate", "up")
WINDOWS = {
    "ccdiagkv01": ("encoded", "diagnostic", 0, "AB", ("kv",), (0,)),
    "ccdiagzero01": ("encoded", "diagnostic", 0, "AB", ("q128", "zero"), (0,)),
    "ccdiagchain01": ("fp32", "diagnostic", 0, "AB", ("kv",), (0,)),
    "ccdiagchain02": ("fp32", "diagnostic", 0, "AB", REAL[1:], (0,)),
    "ccpilotchain01": ("fp32", "screen", 6, "AB", REAL, (0,)),
    "ccconfirmchain01": ("fp32", "confirm", 24, "BA", REAL, (0, 1)),
}
ARMS = ("raw", "compact")
TENSOR_KEYS = {"x", "a", "w", "s", "meta", "raw", "compact", "output", "original_a"}


def storage(shape):
    m, n, g, pitch = shape
    slices = g // 32
    return dict(input=m*g*128, weights_and_scales=34*n*g, activation=128*(g*32+64), added_factors=8192*slices,
                metadata=m*slices*64, raw_partial=slices*128*n*4, compact_partial=slices*m*n*4,
                raw_partial_live_read=slices*m*3*n*4, compact_partial_live_read=slices*m*n*4,
                output=((m-1)*pitch+n)*4)


def poison(size):
    return sha256(b"\xa5" * size).hexdigest()


def validate_trials(row, commands):
    count, first = row["pairs"], row["first"]
    schedule = list(trial_order(count, first, row["warmup"])) if count else [(0, sym) for sym in first]
    require(row["waits"] == len(schedule) and row["setup_launches"] == 0 and row["transfer_bytes_in_trials"] == 0
            and len(row["trial_outputs"]) == len(row["trials"]) == len(schedule), "trial coverage or timing boundary")
    expected = row["outputs"]
    end = 0
    for index, (scheduled, trial, output) in enumerate(zip(schedule, row["trials"], row["trial_outputs"], strict=True)):
        pair, arm, start, elapsed, launch, wait = trial
        require((pair, arm) == scheduled and all(type(x) is int for x in (pair, start, elapsed, launch, wait)) and
                (index != 0 or start == 0) and start >= end and min(launch, wait) >= 0 and 0 < launch+wait <= elapsed
                and output == expected[ARMS[arm == "B"]], "trial order, clocks or word digest")
        end = start + elapsed
    for pd, queues in enumerate(row["queues"]):
        require(len(queues) == 8 and all(type(v) is int and v >= 0 for v in queues)
                and sum(queues) == (len(schedule)*commands if row["pd"] == pd else 0), "physical launches")
    require(len(row["queues"]) == 2, "two queue domains")


def validate_case(row):
    path, stage, pairs, first, labels, domains = WINDOWS[row["window"]]
    label, pd, shape = row["sample"], row["pd"], row["shape"]
    require(label in labels and type(pd) is int and pd in domains and len(shape) == 4 and
            all(type(x) is int for x in shape) and tuple(shape) == SHAPES[label], "calibrated geometry and domain")
    require((row["path"], row["stage"], row["pairs"], row["first"], row["warmup"], row["id"]) ==
            (path, stage, pairs, first, bool(pairs), f'{row["window"]}/{label}-pd{pd}'), "case or pair design")
    require(row["images"] == ({**IMAGES, **PACKS} if path == "fp32" else IMAGES) and
            all(ishash(row[k]) for k in ("proof_sha256", "native_sha256", "grants_sha256", "fixture_sha256")),
            "execution and fixture identities")
    sizes = storage(shape)
    require(row["logical_bytes"] == sizes and len(row["arms"]) == 2 and tuple(row["arms"]) == ARMS,
            "physical and logical spans or arm identity")
    inputs = row["tensors"]
    keys = TENSOR_KEYS | ({"original_a_poisoned"} if path == "fp32" else set())
    require(set(inputs) == keys and all(map(ishash, inputs.values())), "tensor digest inventory")
    verification = row["verification"]
    outputs = row["outputs"]
    require(set(verification) == set(outputs) == set(ARMS) and all(map(ishash, outputs.values()))
            and outputs["raw"] == outputs["compact"], "two-arm final word equivalence")
    if label == "zero":
        require(row["accuracy"] is None and row["original_q8_0_sha256"] is None and row["zero_sign_changes"] == {
                    "raw": {"output": 864, "partial": 8192}, "compact": {"output": 864, "partial": 1797}},
                "signed-zero diagnostic mask and counts")
        require(outputs["raw"] != inputs["output"] and all(set(v) == {"partial"} and ishash(v["partial"])
                for v in verification.values()), "zero reference evidence")
        require(all(verification[arm]["partial"] != inputs[arm] for arm in ARMS), "zero intermediate characterization")
    else:
        require(row["zero_sign_changes"] is None and ishash(row["original_q8_0_sha256"]) and
                outputs["raw"] == inputs["output"], "strict reference evidence")
        numbers(row["accuracy"]["relative_l2"], shape[0], .001)
        numbers([row["accuracy"]["max_abs"]], 1, .001)
        require(ishash(row["accuracy"]["fp64_direct_sha256"]), "independent FP64 direct identity")
        if path == "encoded":
            require(verification == {arm: {"partial": inputs[arm]} for arm in ARMS}, "complete encoded scratches")
        else:
            require(verification == {
                "raw": {"a": inputs["original_a_poisoned"], "meta": inputs["meta"], "raw": inputs["raw"],
                        "compact": poison(sizes["compact_partial"])},
                "compact": {"a": inputs["a"], "meta": inputs["meta"], "raw": poison(sizes["raw_partial"]),
                            "compact": inputs["compact"]},
            }, "complete chain intermediates and poison")
    commands = 3 if path == "fp32" else 2
    require(row["commands"] == [commands] * 2 and row["readbacks"] == len(row["trials"]) + (8 if path == "fp32" else 2),
            "launch graph or retained file inventory")
    validate_trials(row, commands)
    telemetry(row)
    return measure(row) if pairs else None


def analyze(doc):
    require(set(doc) == {"schema", "control", "certificates", "windows", "cases"} and
            doc["schema"] == "k2rt.hpc.compact.v1" and doc["control"] == CONTROL and doc["certificates"] == CERTIFICATES
            and set(doc["windows"]) == set(WINDOWS), "incomplete compact study")
    for record in doc["windows"].values():
        require(set(record) == {"receipt_sha256", "manifest_sha256", "window_sha256"} and
                all(map(ishash, record.values())), "original operator window identities")
    wanted = {(tag, label, pd) for tag, (_, _, _, _, labels, pds) in WINDOWS.items() for label in labels for pd in pds}
    numeric, recorded = [], {}
    for case in doc["cases"]:
        key = case["window"], case["sample"], case["pd"]
        require(key in wanted, "duplicate or unknown case")
        wanted.remove(key)
        result = validate_case(case)
        identity = (case["shape"], {k: v for k, v in case["tensors"].items() if k != "original_a_poisoned"},
                    case["original_q8_0_sha256"], case["accuracy"])
        require(recorded.setdefault(case["sample"], identity) == identity, "changed original fixture contract")
        if result is not None:
            numeric.append(dict(sample=case["sample"], stage=case["stage"], **result))
    require(not wanted, "omitted case")
    return numeric


def replay(doc):
    try:
        result = analyze(doc)
        require(canonical(doc) == PUBLISHED, "unregistered, changed or incomplete compact ledger")
        return result
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ZeroDivisionError) as exc:
        raise ValueError("malformed compact ledger") from exc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    raw = args.ledger.read_bytes()
    rows = replay(json.loads(raw))
    if args.json:
        print(json.dumps(dict(sha256=sha256(raw).hexdigest(), results=rows), allow_nan=False))
    else:
        for row in rows:
            print(row["id"], round(row["a_ns"]/1000, 2), round(row["b_ns"]/1000, 2),
                  round(row["ab"], 4), round(row["ba"], 4), round(row["ratio"], 4), row.get("ci95", "screen"))


if __name__ == "__main__":
    main()
