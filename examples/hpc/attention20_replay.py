# SPDX-License-Identifier: Apache-2.0
"""Replay the published mainline attention graph measurements without the device."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from compiler.v04 import attention20 as attn
from examples.hpc.attention20 import COUNTS, XRE_PIN
from tools.hpc.evidence import canonical, ishash, numbers, require
from tools.hpc.replay import interval
from tools.hpc import rounds, segments


SCHEMA = "k2rt.attention20.mainline.v1"
PUBLISHED = "edb0c5d9ac4023f08f2d54acf296a7aa37060357b01d248435d19b8a75c42a8f"
PROVIDER = "ba24b0217dcc8d7c808194e68cfdb19761a1818417936ed1f62b9a2c44f1c09c"
ARMS = {"one": "AD", "four": "AD", "hold-one": "AD", "hold-four": "AD", "tail4099": "ABD", "tail16381": "ABD"}
WINDOWS = {
    "smoke": (0, (("one", 0),)),
    "calibration": (4, tuple((case, pd) for case in ("one", "four", "tail4099") for pd in (0, 1))),
    "holdout": (24, tuple((case, pd) for case in ("hold-one", "hold-four", "tail16381") for pd in (0, 1))),
    "framework": (0, (("hold-one", 0),)),
    "recheck_smoke": (0, (("one", 0),)),
    "recheck_framework": (0, (("hold-one", 0),)),
}


def catalog(directory):
    result = {}
    for name, validate, kind in (("dot", rounds.replay, "dot"), ("segments", segments.replay, "d32")):
        ledger = json.loads((directory / f"hpc-{name}.json").read_bytes())
        validate(ledger)
        for row in ledger["cases"]:
            if row["kind"] == kind and row["stage"] == "confirm":
                result[row["sample"], row["pd"]] = row
    return result


def shape_for(case, shape, visible, arm):
    if case.startswith("tail"):
        contract = attn.SPLIT64_32 if arm == "D" else attn.ORDERED32
    else:
        contract = attn.ORDERED128
    return attn.Request(contract, tuple(shape), tuple(visible))


def readback_for(prior, arm):
    evidence = prior["outputs"][arm]
    if prior["kind"] == "d32":
        return {k: evidence[k] for k in ("scratch", "output", "canonical_scratch")}
    return {k: evidence[k] for k in ("scratch", "output")}


def measure(row, phase, count, prior):
    name, pd, arms = row["case"], row["pd"], row["arms"]
    require(arms == ("D" if phase.endswith("framework") else ARMS[name]), "attention arm inventory")
    require(row["mapped_xre"] == (XRE_PIN if phase.startswith("recheck_") else None), "attention loaded XRE evidence")
    require(row["shape"] == prior["shape"] and row["visible"] == prior["visible"]
            and row["inputs"] == prior["inputs"] and row["reference"] == prior["reference"]
            and row["proof"] == prior["proof"], "attention geometry, input or oracle identity")
    sample_count, levels, peaks = row["samples"], row["max_temp_c"], row["hbm_peak_bytes"]
    require(type(sample_count) is int and sample_count >= 1 and len(levels) == len(peaks) == 2
            and all(type(x) is int and 0 < x < 75 for x in levels)
            and all(type(x) is int and 0 <= x for x in peaks) and peaks[1-pd] == 0,
            "attention sampled telemetry")
    require(set(row["outputs"]) == set(row["accuracy"]) == set(arms), "attention output arm inventory")
    required_images = {}
    for arm in arms:
        request = shape_for(name, row["shape"], row["visible"], arm)
        for label, _, pin in attn.images_for(request, arm):
            required_images[label] = pin
        require(row["outputs"][arm] == readback_for(prior, arm), "attention byte result differs from linked proof")
        scores = row["accuracy"][arm]
        require(scores == prior["accuracy"][arm], "attention direct-reference metrics differ")
        numbers([scores["max_relative_l2"]], 1, .001)
    require(row["images"] == required_images, "attention graph image identities")

    selected = {shape_for(name, row["shape"], row["visible"], a).contract for a in arms}
    require(set(row["selected"]) == selected and set(row["plans"]) == set(arms), "attention route inventory")
    for decision in (*row["selected"].values(), *row["plans"].values()):
        core = {k: v for k, v in decision.items() if k != "decision_sha256"}
        require(decision["decision_sha256"] == canonical(core) and decision["recipes"] == [decision["recipe"]]
                and ishash(decision["key"]) and len(decision["proofs"]) == len(decision["selections"]) == 1
                and all(map(ishash, (*decision["proofs"], *decision["selections"])))
                and type(decision["score_ns"]) is int and decision["score_ns"] > 0, "attention registry decision")
    for arm, decision in row["plans"].items():
        width = shape_for(name, row["shape"], row["visible"], arm).width
        require(decision["recipe"] == f"d{width}.{arm}", "attention executed registry arm")
    for contract, decision in row["selected"].items():
        require(decision["recipe"] == ("d128.D" if contract == attn.ORDERED128 else "d32.B" if contract == attn.ORDERED32 else "d32.D"),
                "attention preferred registry arm")

    trials = row["trials"]
    require(len(trials) == (count + 1) * len(arms) and row["readback_count"] == 2 * len(trials), "attention trial/readback inventory")
    for i, trial in enumerate(trials):
        number, idx = divmod(i, len(arms))
        order = arms if number == 0 or number % 2 else arms[::-1]
        exact = (number, order[idx], order)
        require(tuple(trial[:3]) == exact and type(trial[0]) is int, "attention trial order")
        duration, launch, wait, upload, download = trial[3:]
        require(all(type(x) is int and x >= 0 for x in (launch, wait, upload, download)), "attention trial counters")
        request = shape_for(name, row["shape"], row["visible"], trial[1])
        if phase.endswith("framework"):
            require(duration is None and upload == sum(request.shape.spans[:-1])
                    and download == request.shape.spans[-1] + 512 and launch + wait > 0, "attention PyTorch transfer boundary")
        else:
            require(type(duration) is int and duration >= launch + wait > 0 and upload == download == 0,
                    "attention resident timing boundary")
    require(row["launches"] == len(trials) * COUNTS["launches"] and row["waits"] == len(trials) * COUNTS["waits"],
            "attention launch and wait inventory")
    times = {arm: [t[3] for t in trials if t[0] > 0 and t[1] == arm] for arm in arms}
    warm = {arm: median(values) for arm, values in times.items()} if count else {}
    pairs = {}
    for i in range(1, len(arms)):
        base, new = arms[0], arms[i]
        if count:
            forward = [times[base][j] / times[new][j] for j in range(0, count, 2)]
            reverse = [times[base][j] / times[new][j] for j in range(1, count, 2)]
            pairs[new] = dict(forward=median(forward), reverse=median(reverse), combined=median(forward + reverse))
            if count == 24:
                pairs[new]["ci95"] = interval(forward, reverse)
    return dict(phase=phase, case=name, pd=pd, launches=row["launches"], warm_median_ns=warm, pairs=pairs)


def analyze(document, prior, *, complete=True):
    require(document["schema"] == SCHEMA and document["provider"] == PROVIDER, "mainline attention provider or schema")
    windows = document["windows"]
    require(windows and set(windows) <= WINDOWS.keys() and (not complete or set(windows) == WINDOWS.keys()), "attention window inventory")
    results = []
    for phase, (rounds_count, expected) in WINDOWS.items():
        if phase not in windows:
            continue
        win = windows[phase]
        cases, hashes = win["cases"], win["sha256"]
        require(set(hashes) == {"baseline", "manifest", "receipt", "window", "readback"} and all(map(ishash, hashes.values())),
                "attention raw window identities")
        require(tuple((c["case"], c["pd"]) for c in cases) == expected, "attention window case inventory")
        require(win["posture"] == {"whole_card_lock": True, "same_identity": True, "idle_before": True,
                                   "idle_after": True, "all_retired": True, "guards": True}, "attention window posture")
        previous = [[0] * 8 for _ in range(2)]
        for case in cases:
            pd = case["pd"]
            require(case["issued_before"] == previous and len(case["issued_after"]) == 2, "attention window queue continuity")
            for domain, queues in enumerate(case["issued_after"]):
                require(len(queues) == 8 and all(type(v) is int and v >= p for p, v in zip(previous[domain], queues, strict=True))
                        and sum(queues) - sum(previous[domain]) == (case["launches"] if domain == pd else 0), "attention task attribution")
            previous = case["issued_after"]
            results.append(measure(case, phase, rounds_count, prior[case["case"], pd]))
    return results


def replay(path):
    doc = json.loads(path.read_bytes())
    require(canonical(doc) == PUBLISHED, "unreviewed or altered mainline attention ledger")
    return analyze(doc, catalog(path.parent))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.ledger), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
