#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the archived Flow16 graph transaction and its dual-engine batch receipts."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import re
from statistics import median
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.transport.receipt16 import confirmed_delta, parse_provider, zero_receipts
from tools.replay_direct15 import logits_digest


SCHEMA = "k2rt.flow16.graph.v1"
PHASES = ("prepared", "remove_stock", "insert_candidate", "candidate_ready", "trial", "drained",
          "remove_candidate", "restore_stock", "stock_ready", "stock_verified")
STOCK = "8CF75387174F7A3E77321BC"
CANDIDATE = "1F175B6CB4A9F1FF372B302"
CANDIDATE_SHA = "6ca78011300b85c881a1a623ff96fb546d6c43d50ad62609c963680c7bf71171"
XRE_SHA = "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0"
KEYS = ("direct_calls", "direct_bytes", "direct_api_ns", "bridge_calls", "bridge_bytes", "copy_bytes")
ORDER = ("host_bridge", "strict_direct", "strict_direct", "host_bridge")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def receipts(values):
    need(len(values) == 2, "Flow16 physical engine count")
    return parse_provider(("END16 1 " + " ".join(values)).encode("ascii"))[1]


def lifecycle(window):
    names = tuple(row[0] for row in window["events"])
    stamps = [row[1] for row in window["events"]]
    need(names == PHASES and stamps[0] == 0 and all(a < b for a, b in zip(stamps, stamps[1:])),
         "Flow16 transaction ordering")
    need(window["module_operations"] == [0]*6 and window["locks"] == 2
         and window["idle_and_unchanged_services"] is True and window["safe_to_unload"] is True
         and window["loaded_srcversions"] == [STOCK, CANDIDATE, STOCK], "Flow16 restoration receipt")
    need(window["candidate_sha256"] == CANDIDATE_SHA
         and window["candidate_build_id"] == "e9f4f4cd75387766a9eee4ae5a801d81116bef7f"
         and window["xre_sha256"] == XRE_SHA, "Flow16 module or SDK identity")
    return dict(transaction_ns=stamps[-1], guarded_workload_ns=stamps[5]-stamps[4])


def arm_receipt(arm, initial):
    direct = arm["mode"] == "strict_direct"
    want = dict(direct_calls=1404 if direct else 0, direct_bytes=22339584 if direct else 0,
                bridge_calls=1656 if direct else None,
                bridge_bytes=237975552 if direct else 260315136, copy_bytes=260315136)
    total = arm["counters"]
    need(all(total[key] == value for key, value in want.items())
         and (total["direct_api_ns"] > 0 if direct else total["direct_api_ns"] == 0)
         and arm["compute_queues"] == [20808, 6156] and arm["guard_passes"] == 2
         and arm["retired"] is True, "Flow16 case inventory or retirement")
    need(arm["bridge_commands_from_lowering"] == (None if direct else 3060)
         and arm["legacy_direct_log_count"] == 0 and valid_sha(arm["numerical_receipt_sha256"]),
         "Flow16 route scope and provenance")
    slots = [[i, j] for i in range(3) for j in range(6)]
    calls = arm["calls"]
    need([call["step"] for call in calls] == slots, "Flow16 exact graph call inventory")
    need(all(call["passed"] is True and call["top1"] == call["ordered_top5"] == 1
             and call["fp32_values"] == 130560 and 0 <= call["relative_l2"] <= 0.002
             for call in calls), "Flow16 model output evidence")
    for key in KEYS:
        if key == "bridge_calls" and not direct:
            need(all(call["counts"][key] is None for call in calls), "host bridge counter provenance")
        else:
            need(sum(call["counts"][key] for call in calls) == total[key], "Flow16 graph counter coverage")
    need(all(call["counts"]["copy_bytes"] == call["counts"]["direct_bytes"] + call["counts"]["bridge_bytes"]
             and len(call["host_bytes"]) == 2 and all(type(n) is int and n >= 0 for n in call["host_bytes"])
             for call in calls), "Flow16 graph bytes incongruent")
    previous = initial
    batches = arm["batches"]
    need(len(batches) == (18 if direct else 0) and arm["broker_commits"] == len(batches),
         "Flow16 graph-level broker count")
    if direct:
        for seq, (batch, call) in enumerate(zip(batches, calls, strict=True), 1):
            need(batch["ordinal"] == seq and receipts(batch["before"]) == previous,
                 "Flow16 cross-batch sequence changed")
            actual = receipts(batch["kernel"])
            expected = receipts(batch["provider"])
            changes = confirmed_delta(previous, actual, expected)
            need(sum(n for n, _ in changes) == call["counts"]["direct_calls"]
                 and sum(b for _, b in changes) == call["counts"]["direct_bytes"] and
                 [list(row) for row in changes] == batch["delta"], "Flow16 graph/provider/kernel delta")
            previous = actual
        counts = [(previous[i].completed-initial[i].completed, previous[i].bytes-initial[i].bytes)
                  for i in (0, 1)]
        need(counts == [(648, 5308416), (756, 17031168)], "Flow16 source-domain receipt totals")
    else:
        counts = [(0, 0), (0, 0)]
    clock = arm["generations"]
    need([row["tokens"] for row in clock] == [6, 6, 6]
         and all(0 < row["prefill_ns"] < row["request_ns"] and 0 < row["decode_ns"] < row["request_ns"]
                 for row in clock), "Flow16 request denominator")
    return previous, dict(route=arm["mode"], confirmed_calls=total["direct_calls"], per_engine=counts,
                          confirmed_bytes=total["direct_bytes"], host_bridged_bytes=total["bridge_bytes"],
                          broker_round_trips=2*len(batches), request_ns=median(row["request_ns"] for row in clock),
                          decode_ns=median(row["decode_ns"] for row in clock))


def replay(document, local=None):
    need(document["schema"] == SCHEMA, "Flow16 schema")
    fixture = document["fixture"]
    need(all(valid_sha(fixture[key]) for key in ("weights_sha256", "provider_sha256", "reference_sha256",
                                                 "transaction_sha256", "batch_journal_sha256", "images_sha256"))
         and len(fixture["command_sha256"]) == 6 and all(valid_sha(s) for s in fixture["command_sha256"]),
         "Flow16 reference or program identity")
    timing = lifecycle(document["window"])
    arms = document["arms"]
    need(tuple(arm["mode"] for arm in arms) == ORDER and [arm["index"] for arm in arms] == list(range(4)),
         "Flow16 ABBA arm order")
    horizon = zero_receipts()
    summaries = []
    for arm in arms:
        horizon, summary = arm_receipt(arm, horizon)
        summaries.append(summary)
    need(sum(row.completed for row in horizon) == 2808, "Flow16 transaction total")
    for h, f in ((0, 1), (3, 2)):
        for host, direct in zip(arms[h]["calls"], arms[f]["calls"], strict=True):
            need(all(a-b == direct["counts"]["direct_bytes"]
                     for a, b in zip(host["host_bytes"], direct["host_bytes"], strict=True)),
                 "Flow16 host byte displacement")
    readbacks = document["readbacks"]
    need([row[0] for row in readbacks] == [f"model-{i:02}-{j:02}.npz" for i in range(3) for j in range(6)],
         "Flow16 logit array inventory")
    for name, identities in readbacks:
        need(len(identities) == 5 and len(set(identities)) == 1 and valid_sha(identities[0]),
             "Flow16 FP32 readback bit equality")
        if local is not None:
            need(all(logits_digest(directory, name) == identities[i] for i, directory in enumerate(local)),
                 "Flow16 raw logits differ")
    times = [[row["request_ns"] for row in arm["generations"]] for arm in arms]
    host, direct = median(times[0]+times[3]), median(times[1]+times[2])
    return timing | dict(arms=summaries, host_median_ns=host, direct_median_ns=direct,
                         direct_change_percent=100*(direct-host)/host, bitwise_equal_readbacks=72,
                         fp32_values_per_arm=18*130560)


def self_test(document):
    mutations = (
        (("window", "safe_to_unload"), False, "restoration"),
        (("arms", 1, "batches", 0, "kernel", 0), "36 294912 1234567890abcdef", "disagree"),
        (("arms", 2, "batches", 0, "before", 0), "0 0 cbf29ce484222325", "sequence"),
        (("arms", 0, "calls", 0, "host_bytes", 0), 0, "byte displacement"),
        (("readbacks", 0, 1, 4), "0"*64, "bit equality"),
    )
    for path, invalid, reason in mutations:
        altered = deepcopy(document)
        target = altered
        for component in path[:-1]:
            target = target[component]
        target[path[-1]] = invalid
        try:
            replay(altered)
        except ValueError as error:
            need(reason in str(error), "Flow16 rejected the mutation at an unrelated gate")
        else:
            raise ValueError(f"Flow16 accepted invalid {reason} evidence")
    return len(mutations)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=ROOT / "docs/research/flow16.json")
    cli.add_argument("--compare-npz", type=Path, nargs=4, metavar=("HOST_0", "DIRECT_1", "DIRECT_2", "HOST_3"))
    cli.add_argument("--reference-npz", type=Path, help="check the archived host export as a fifth directory")
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    local = args.compare_npz
    if args.reference_npz is not None:
        if local is None:
            cli.error("--reference-npz requires --compare-npz")
        local.append(args.reference_npz)
    document = json.loads(args.evidence.read_bytes())
    result = replay(document, local)
    if args.self_test:
        result["negative_controls"] = self_test(document)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
