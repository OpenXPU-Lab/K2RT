# SPDX-License-Identifier: Apache-2.0
"""Verify the historical real-device MiniCPM W8A16 reuse receipts without opening a provider."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys


# The previous standalone audit scripts import siblings by their script names.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "minicpm"))
from audit_capture import routes
from audit_capture_index import inspect
from audit_locked import compare
from audit_replay import evaluate
from dispatch_volume import report


PINS = {
    "vllm-control-fixed-capture-03/events.tsv": "fa161f730766bbb976b2a1b72be7e3d81d558d645a5cf8e78ee05dc640314ca6",
    "vllm-control-fixed-capture-03/capture-index.json": "4168204ae59c2912c02770c297b08d1645424a5ea194bcf4f89b74c61e929883",
    "replay-control-02/stdout.log": "aa36b0a1ef526d4b49ef5011527718b341c4277c5ee5fbbbe2f39ea63b520f49",
    "replay-k2rt-02/stdout.log": "224788cbd63b7ca6765040ed3cd08296d11a66ab35b0400a9fbbbdf1cf6e3ec6",
    "replay-control-02/summary.json": "92ae89d93db68bcabb58b40bc8f9bc18397ba836c1768f379579080eb99c4a16",
    "replay-k2rt-02/summary.json": "ed98188e6652bf882fa1e941a3455b4e8466dcf179f891b0e693146e2f3c749a",
    "locked-control-02/events/events.tsv": "9da13a6e705c7a6569f44cab4c89dc5f94d09496a1fdb6287941169f82e0a489",
    "locked-k2rt-02/events/events.tsv": "c34f45c83f60add68276c4796603b2897da746c3acb1eec7b39c81948980b139",
    "locked-control-02/summary.json": "3b801f9f40b728caf33e40ecbb53c332458f6986fac35bc8fb8c30cbecf2065a",
    "locked-k2rt-02/summary.json": "62efa513c2852de8b7b660d85cd48c6bbf030e0913ea76e7da1b87c5d9158c51",
    "locked-control-02/locked/routes.json": "6a0e3add68fbcab1b4b690573120ec93867abcfe9b2156ef061f27690e90c0cd",
    "locked-control-02/locked/single.json": "f7e57c998aa09dee411a11efd9bc62edfb716cdba382adf10a9f6299ea67424f",
    "locked-control-02/locked/eight-rows.json": "de45be610bc4c0363f1b8b12f80968ac32d2d01686e70f3f59063bf4001c628a",
    "locked-control-02/locked/same.json": "f7487ed4601bfb69cc3a8b7b462e6bcb25bd386c2f0f12828a0edc63158ca1c8",
    "locked-control-02/locked/mixed.json": "7ee955ee96c6e054abad1f66daf5ac04ae8292e5a07032ae41fd8150f7e27c3e",
    "locked-control-02/locked/reverse.json": "f02bc60ce152d3874057202e6f11e5f32486217b9740f46a4817e4d22c072315",
    "locked-control-02/locked/single-zh.json": "276957aa5aa842950c7b1172ae2cd9ebc56c36d069e78eced8c0787c8aa59773",
    "locked-k2rt-02/locked/routes.json": "3f7c50d171e9466e116f9b56ca736cc452de892445d940b786e923fcff31fc42",
    "locked-k2rt-02/locked/single.json": "d12f89a6d7375b6f1da979ab9cb709e95460063e18b6800d14600a96f578f128",
    "locked-k2rt-02/locked/eight-rows.json": "7ecbc915a492c43ef3d2a74489920991b5250cf6f4a43879f00eca301740aefd",
    "locked-k2rt-02/locked/same.json": "22642bfe98454092b1ad13d038257630741d86571b6cb6637d3ecd66c84c889b",
    "locked-k2rt-02/locked/mixed.json": "7ff24d7ffe6a88a86dbfc3e8dd66c1b5ba4bf8ed8008cc16729d295cf39ce8e4",
    "locked-k2rt-02/locked/reverse.json": "5880a82be06c6dde56cfd87c1d0965426e9a3a09e77490c96442945cf9292644",
    "locked-k2rt-02/locked/single-zh.json": "5e34f3482b22380c2692702f4e5b6e05487e1df50d0fb62079666dec2fb11cd8",
}


def frozen_paths(root):
    files = {}
    for name, digest in PINS.items():
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"expected a regular archive file at {name}")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"archive identity mismatch at {name}")
        files[name] = path
    return files


def queue_totals(path):
    window = json.loads(path.read_bytes())
    if window["status"] != "pass" or window["safe"] is not True:
        raise ValueError("historical window did not retire safely")
    totals = []
    for pd in ("0", "1"):
        values = window["queue_delta"][pd]
        if len(values) != 8 or any(type(value) is not int or value < 0 for value in values):
            raise ValueError("invalid physical queue deltas")
        totals.append(sum(values))
    if totals[0] != 0 or totals[1] == 0:
        raise ValueError("unexpected physical routing")
    return totals


def verify(root):
    root = root.resolve(strict=True)
    paths = frozen_paths(root)
    capture = root / "vllm-control-fixed-capture-03"
    trace = paths["vllm-control-fixed-capture-03/events.tsv"]
    source = routes(trace)
    index = inspect(capture)
    replay = evaluate(trace, paths["replay-control-02/stdout.log"], paths["replay-k2rt-02/stdout.log"])
    if replay["calls"] != 222 or any(row["cross"] or row["label"] in ("original", "repeat") for row in replay["detail"]):
        raise ValueError("same-contract replay mismatch")
    replay_arms = ["replay-control-02", "replay-k2rt-02"]
    serve_arms = ["locked-control-02", "locked-k2rt-02"]
    locked = compare(*(root / arm for arm in serve_arms))
    if not locked["identical"] or locked["choices"] != 27 or locked["tokens"] != 108:
        raise ValueError("locked request equivalence failed")
    sizes = report(trace)["total"]
    labels = {label: {"calls": sum(group["calls"] for group in groups.values()),
                      "fp16_words": sum(group["words"] for group in groups.values()),
                      "cross_provider_changed_calls": sum(group["different_calls"] for group in groups.values()),
                      "changed_vs_captured_k2rt_words": sum(group["k2rt_different_words"] for group in groups.values())}
              for label, groups in sorted(replay["summary"].items())}
    return {
        "scope": "frozen historical receipts; no device calls or timing estimate",
        "capture": {"sha256": source["events_sha"], "retained_capture_events": index["kept"],
                    "capture_index_entries": index["files"], "capture_index_bytes": index["total"],
                    "effective_weight_ids": source["effective"]},
        "operator_replay": {"calls_per_provider": replay["calls"], "labels": labels,
                            "queue_deltas_control_then_k2rt": [queue_totals(paths[f"{arm}/summary.json"])
                                                               for arm in replay_arms]},
        "locked_generation": {"request_choices": locked["choices"], "exact_output_tokens": locked["tokens"],
                              "abi_calls_per_provider": sum(g["calls"] for g in locked["groups"].values()),
                              "linear_projections_per_provider": sum(g["fc"] for g in locked["groups"].values()),
                              "queue_deltas_control_then_k2rt": [queue_totals(paths[f"{arm}/summary.json"])
                                                                 for arm in serve_arms]},
        "captured_argument_bytes": {"input": sizes["input_bytes"], "output": sizes["output_bytes"]},
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="directory containing the original five window directories")
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.archive), indent=2, sort_keys=True))
