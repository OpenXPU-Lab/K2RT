"""Reconcile the new framework checks and the distinctly classified archived evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def pinned(path):
    return {"archive_path": path.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def matrix(upstream, cpu, prior_iree, prior_ggml, ggml_partition):
    upstream_json, cpu_json, iree_json = [json.loads(path.read_bytes()) for path in (upstream, cpu, prior_iree)]
    rms = iree_json["cases"]["rms"]
    if (upstream_json["contracts_reviewed"], upstream_json["standard_k2rt_server_contracts_executed"],
        cpu_json["layers_total"], cpu_json["device_execution"], rms["status"]) != (5, 0, 42, False, "pass"):
        raise ValueError("unrecognized source audit or test execution scope")
    ggml_text, partition = prior_ggml.read_text(), ggml_partition.read_text()
    match = re.search(r"GGML_OK m=(\d+) n=(\d+) k=(\d+) max_abs=([.\d+e-]+) graphs=(\d+) nodes=(\d+)", ggml_text)
    sched = re.search(r"GGML_PARTITION_OK passes=(\d+) splits_each=(\d+) card_nodes=(\d+) cpu_nodes=(\d+)", partition)
    if match is None or sched is None or "fixture_host_expanded=1" not in ggml_text or "op=SQRT" not in ggml_text:
        raise ValueError("incomplete GGML historical evidence")
    m, n, k, absolute, graphs, nodes = match.groups()
    runs, splits, card, host = map(int, sched.groups())
    torch, ort = (cpu_json["frameworks"][framework] for framework in ("pytorch", "onnxruntime"))
    node_receipt = ort["executed_nodes"], ort["graph_nodes"]
    if node_receipt != (14, 14) or torch["wrong_shape_and_dtype_rejections"] != 2 or ort["wrong_shape_and_dtype_rejections"] != 2:
        raise ValueError("incomplete CPU framework evidence")
    return {
        "source_identities": upstream_json["local_sources"],
        "new_physical_device_tasks": 0,
        "new_complete_minicpm_layers": 0,
        "frameworks": {
            "vllm": {
                "version": upstream_json["version"], "classification": "source only",
                "source_audit": pinned(upstream),
                "contracts_reviewed": [upstream_json["contracts_reviewed"], upstream_json["contracts_in_scope"]],
                "matching_anchors": [upstream_json["matching_source_anchors"], upstream_json["declared_source_anchors"]],
                "standard_k2rt_contracts_run": [0, 5], "standard_k2rt_model_layers_run": [0, 42],
                "unimplemented": ["strict K2RT platform registration", "worker", "model runner",
                                  "attention backend", "KV ownership bridge"],
            },
            "pytorch": {
                "version": torch["version"], "classification": "new explicit CPU tensor arithmetic",
                "layer_boundaries": 1, "full_layers": [0, 42], "receipt": pinned(cpu),
                "residual_words_exact": [torch["residual"]["equal_words"], torch["residual"]["total_words"]],
                "normalized_words_exact": [torch["normalized"]["equal_words"], torch["normalized"]["total_words"]],
                "normalized_max_ulp": torch["normalized"]["max_ulp"], "invalid_shape_dtype_rejections": [2, 2],
                "privateuse1_k2rt_v02_device_boundaries_run": 0,
            },
            "onnxruntime": {
                "version": ort["version"], "classification": "new explicit CPUExecutionProvider",
                "layer_boundaries": 1, "full_layers": [0, 42], "receipt": pinned(cpu),
                "residual_words_exact": [ort["residual"]["equal_words"], ort["residual"]["total_words"]],
                "normalized_words_exact": [ort["normalized"]["equal_words"], ort["normalized"]["total_words"]],
                "nodes_at_verified_provider": list(node_receipt), "python_fallback": ort["python_fallback"],
                "invalid_shape_dtype_rejections": [2, 2], "k2rt_device_nodes_run": 0,
            },
            "iree": {
                "classification": "archived CPU LLVM reference",
                "receipt": pinned(prior_iree), "archived_cpu_cases": [
                    sum(case["status"] == "pass" for case in iree_json["cases"].values()), len(iree_json["cases"])],
                "rms_llvm_cpu_compiler": rms["observations"]["iree"]["compiler"],
                "rms_f32_values": rms["values_checked"], "new_k2rt_hal_model_layers_run": [0, 42],
            },
            "ggml": {
                "classification": "archived GGML adapter with CPU SDK mock and explicit mixed scheduling",
                "fixture_receipt": pinned(prior_ggml), "partition_receipt": pinned(ggml_partition),
                "real_weight_projection_m_n_k": [int(m), int(n), int(k)],
                "fixture_output_max_abs": float(absolute), "mock_graphs": int(graphs), "mock_nodes": int(nodes),
                "mixed_scheduler_runs": runs, "mixed_splits_per_run": splits,
                "mixed_mock_nodes": [card, card + host], "mixed_cpu_nodes": [host, card + host],
                "new_gguf_low_bit_kernel_nodes_run": 0,
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "cpu", "prior_iree", "prior_ggml", "ggml_partition"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = matrix(args.upstream, args.cpu, args.prior_iree, args.prior_ggml, args.ggml_partition)
    print(json.dumps(result, indent=2))
