"""Summarize route differences while preserving timing mode, identity, and scope."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import median

from analyze import FIXTURE, ROUTE, audit, check, ms


METRICS = ("prefill_application_ns", "request_ttft_ns", "decode_application_ns", "request_decode_ready_ns",
           "request_wall_ns", "decode_application_tok_s", "request_generated_tok_s")


def kernels(prepared):
    return {json.dumps({key: value for key, value in image.items() if key != "pd"}, sort_keys=True)
            for image in prepared["images"]}


def symbol_counts(case):
    result = {}
    for row in case["calls"]:
        if row["repeat"] != 0:
            continue
        count = Counter()
        for symbol, value in row["planned_launches"].items():
            count[symbol.split(":", 1)[1]] += value
        result[row["step"]] = count
    return result


def route_comparison(base, candidate):
    left, right = base["prepared"], candidate["prepared"]
    pkeys = [k for k in ROUTE if k != "images" and left.get(k) != right.get(k)]
    if kernels(left) != kernels(right):
        pkeys.append("image identities or launch ABI")
    if symbol_counts(base) != symbol_counts(candidate):
        pkeys.append("symbol counts")
    profile_changed = left["profile"] != right["profile"]
    placement_changed = left.get("grants") != right.get("grants") or left.get("model_owner") != right.get("model_owner")
    return dict(changes=pkeys, placement_changed=placement_changed, profile_changed=profile_changed)


def workload(case):
    if case["requests"]:
        return {(tuple(request["input_ids"]), tuple(request["generated_ids"])) for request in case["requests"]}
    return {tuple((call["step"], call["phase"], tuple(call["unique_payload"].items())) for call in case["calls"]
                  if call["repeat"] == 0)}


def timing(case):
    result = {}
    if case["requests"]:
        fields = METRICS
        rows = case["requests"]
    else:
        fields = ("application_ns", "submit_and_wait_ns")
        rows = case["calls"]
    for name in fields:
        values = [row.get(name) for row in rows]
        if values and all(value is not None for value in values):
            result[name] = dict(samples=values, median=median(values), min=min(values), max=max(values))
    return result


def output_hashes_by_step(case):
    check("ledger" in case, "expected an audited output ledger")
    prefix = Path(case["ledger"]).parent
    stage = case["prepared"]["stage"]
    out = {}
    for call in case["calls"]:
        repeat, step = call["repeat"], call["step"]
        if stage == "model":
            file = f"model-{repeat:02d}-{step:02d}.npz"
        elif stage == "layer":
            file = f"layer-{repeat:02d}.npz"
        else:
            file = f"component-{repeat:02d}.f32"
        digest = case["tensor_sha256"].get((prefix / file).as_posix())
        if digest is None:
            return {}
        out.setdefault(step, set()).add(digest)
    return out


def comparison(base, candidate):
    reference, target = base["prepared"], candidate["prepared"]
    route = route_comparison(base, candidate)
    placement = route["placement_changed"]
    different_fixture = [key for key in FIXTURE if key != "profile" and reference.get(key) != target.get(key)]
    same_inputs_outputs = workload(base) == workload(candidate)
    same_mode = reference["mode"] == target["mode"]
    same_hardware = base["hardware"] == candidate["hardware"]
    same_protocol = same_hardware and base["sample_protocol"] == candidate["sample_protocol"]
    left_timing, right_timing = timing(base), timing(candidate)
    deltas = {}
    for name in left_timing.keys() & right_timing.keys():
        left, right = left_timing[name]["median"], right_timing[name]["median"]
        deltas[name] = dict(baseline_median=left, candidate_median=right, difference=right - left,
                            change_fraction=(right - left) / left if left else None)
    left_output, right_output = base["tensor_sha256"], candidate["tensor_sha256"]
    left_steps = output_hashes_by_step(base)
    same_files = bool(left_steps) and left_steps == output_hashes_by_step(candidate) and all(len(v) == 1 for v in left_steps.values())
    clean_workload = same_inputs_outputs and not any(key in different_fixture for key in
                                                     ("stage", "weights_sha256", "reference_sha256"))
    if same_mode and same_hardware and clean_workload:
        if reference["mode"] == "tail_wait":
            scope = "observed_same_fixture_tail_wait_delta"
        else:
            scope = "observed_same_fixture_diagnostic_delta"
    elif same_inputs_outputs and same_hardware and clean_workload:
        scope = "diagnostic_mode_change_with_route_change" if route["changes"] or placement else "diagnostic_mode_change"
    else:
        scope = "joint_difference_with_hardware_or_fixture_change"
    return dict(baseline=f"{base['tag']}/{base['case']}", candidate=f"{candidate['tag']}/{candidate['case']}",
                baseline_mode=reference["mode"], candidate_mode=target["mode"],
                baseline_profile=reference["profile"], candidate_profile=target["profile"],
                same_hardware_identity=same_hardware, same_sampling_protocol=same_protocol,
                same_workload=same_inputs_outputs, different_fixture_fields=different_fixture,
                identical_delivered_archive_hashes=same_files,
                identical_archive_paths_and_hashes=bool(left_output) and left_output == right_output, route=route, scope=scope,
                paired_variance_established=False, baseline_timing=left_timing, candidate_timing=right_timing, deltas=deltas,
                baseline_sampled_hbm_B=base["sampled_peak_hbm_bytes_by_pd"],
                candidate_sampled_hbm_B=candidate["sampled_peak_hbm_bytes_by_pd"],
                baseline_monitor_samples=base["hardware_monitor_samples"], candidate_monitor_samples=candidate["hardware_monitor_samples"],
                baseline_median_monitor_interval_ns=base["median_monitor_interval_ns"],
                candidate_median_monitor_interval_ns=candidate["median_monitor_interval_ns"])


def as_markdown(results):
    lines = ["# K2RT v0.4 路线差分", "", "各时长为同一 case 内的样本中位数。无交错配对的分布估计。显存数据为监控采样峰值。", "",
             "| 路线 | 模式 | 预填应用 ms | TTFT ms | 解码应用 ms | 解码就绪差 ms | 请求 ms | 请求变化 | PD0/PD1 采样峰值 B |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in results:
        values = row["candidate_timing"]
        times = [ms(values.get(field, {}).get("median")) for field in METRICS[:5]]
        request = row["deltas"].get("request_wall_ns", {}).get("change_fraction")
        delta = "—" if request is None else f"{request:+.3%}"
        lines.append("| " + " | ".join([row["candidate"], row["candidate_mode"], *times, delta,
                                         str(row["candidate_sampled_hbm_B"])]) + " |")
    lines.append("")
    for row in results:
        changed = ", ".join(row["route"]["changes"])
        lines.append(f"- `{row['candidate']}` 对 `{row['baseline']}`，口径 `{row['scope']}`，变更项 `{changed}`，"
                     f"放置变化 `{row['route']['placement_changed']}`，完整可见归档 SHA-256 一致 `{row['identical_delivered_archive_hashes']}`。")
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    baseline, = audit(args.baseline)["cases"]
    check("error" not in baseline, "baseline failed timing audit")
    results = []
    for path in args.candidate:
        report = audit(path)
        check(report["cases"] and not report["error"], f"{path} failed receipt audit")
        for candidate in report["cases"]:
            check("error" not in candidate, candidate.get("error"))
            results.append(comparison(baseline, candidate))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(as_markdown(results), encoding="utf-8")
    if not args.json and not args.markdown:
        print(as_markdown(results))


if __name__ == "__main__":
    main()
