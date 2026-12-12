"""Verify transferred KL1 tensors with the pinned v0.3 CPU oracle and an exact baseline."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from analyze import audit, check, sha


def pinned_bytes(path, expected):
    data = path.read_bytes()
    check(expected is not None and sha(data) == expected, f"SHA-256 mismatch or missing receipt pin for {path}")
    return data


def read_tensor(receipt_path, case, filename):
    name = str(Path(case["ledger"]).parent / filename).replace("\\", "/")
    path = receipt_path.parent / "runs" / case["case"] / name
    data = pinned_bytes(path, case["tensor_sha256"].get(name))
    return np.load(BytesIO(data), allow_pickle=False), case["tensor_sha256"][name]


def oracle(path, receipt_path, case):
    pins = json.loads(receipt_path.read_bytes())["files"]
    prepared = case["prepared"]
    expected = prepared["reference_sha256"]
    check(pins.get("reference/run.json") == expected, "prepared reference disagrees with admitted receipt")
    run = json.loads(pinned_bytes(path / "run.json", expected))
    check(run["weights_sha256"] == prepared["weights_sha256"], "GGUF differs from the pinned CPU reference")
    for request in case["requests"]:
        check(run["prompt"] == request["input_ids"], "request prompt differs from pinned CPU reference")
        observed = request["generated_ids"]
        check(observed == [row["next_token"] for row in run["calls"][:len(observed)]], "generation differs from CPU trajectory")
    return run, pins


def load_oracle(path, pins, archive):
    check(Path(archive).name == archive, "unsafe CPU reference tensor path")
    data = pinned_bytes(path / archive, pins.get(f"reference/{archive}"))
    return np.load(BytesIO(data), allow_pickle=False)


def diff(actual, expected):
    check(actual.shape == expected.shape and actual.size > 0, f"incompatible tensor shapes {actual.shape}/{expected.shape}")
    check(np.isfinite(actual).all() and np.isfinite(expected).all(), "nonfinite tensor values")
    measured = actual.astype(np.float64)
    reference = expected.astype(np.float64)
    error = measured - reference
    return dict(values=int(error.size), max_abs=float(np.abs(error).max()),
                relative_l2=float(np.linalg.norm(error.ravel()) / max(1e-30, np.linalg.norm(reference.ravel()))))


def dtype_is_f32(tensor):
    check(tensor.dtype.kind == "f" and tensor.dtype.itemsize == 4, "expected FP32 device tensor")


def bitwise_logits(actual, baseline):
    dtype_is_f32(actual)
    dtype_is_f32(baseline)
    check(actual.ndim == baseline.ndim == 2 and actual.shape[1] == baseline.shape[1], "incompatible device logits widths")
    rows = min(len(actual), len(baseline))
    check(rows > 0, "no rows in device logits")
    left, right = (np.ascontiguousarray(tensor[-rows:], dtype="<f4").view("<u4") for tensor in (actual, baseline))
    differences = np.count_nonzero(left != right)
    return dict(words_compared=int(left.size), different_words=int(differences),
                all_rows_both_runs=actual.shape == baseline.shape, rows=rows,
                observed_rows=len(actual), baseline_rows=len(baseline))


def compare_logits(logits, cpu, selected_token):
    dtype_is_f32(logits)
    check(logits.ndim == cpu.ndim == 2 and 0 < len(logits) <= len(cpu), "unexpected logits geometry")
    cpu = cpu[-len(logits):]
    result = diff(logits, cpu)
    observed, expected = (np.argsort(-x, axis=1, kind="stable")[:, :5] for x in (logits, cpu))
    top1 = int(np.count_nonzero(observed[:, 0] == expected[:, 0]))
    token = int(observed[-1, 0])
    result.update(rows=len(logits), top1_matches=top1, ordered_top5_matches=int(np.count_nonzero((observed == expected).all(axis=1))),
                  selected_token=token, passed=(result["relative_l2"] <= .001 and top1 == len(logits) and token == selected_token))
    return result


def baseline_tensors(path, baseline_case):
    result = {}
    for call in baseline_case["calls"]:
        if call["repeat"] != 0:
            continue
        step = call["step"]
        archive, digest = read_tensor(path, baseline_case, f"model-00-{step:02d}.npz")
        with archive:
            result[step] = archive["logits"], digest
    return result


def verify_model(path, case, cpu_path, cpu_run, pins, baseline_case, baseline):
    p = case["prepared"]
    b = baseline_case["prepared"]
    check(all(p[name] == b[name] for name in ("weights_sha256", "reference_sha256")), "baseline reference or weights differ")
    rows = []
    for call in case["calls"]:
        repeat, step = call["repeat"], call["step"]
        oracle_call = cpu_run["calls"][step]
        check(oracle_call["phase"] == call["phase"] and oracle_call["next_token"] == call["selected_token"],
              "call phase or next token differs from CPU reference")
        device, digest = read_tensor(path, case, f"model-{repeat:02d}-{step:02d}.npz")
        with device, load_oracle(cpu_path, pins, oracle_call["archive"]) as cpu:
            logits = device["logits"]
            baseline_logits, baseline_hash = baseline[step]
            comparison = compare_logits(logits, cpu["logits"], call["selected_token"])
            exact = bitwise_logits(logits, baseline_logits)
            auxiliary = {}
            if "layers" in device:
                check(set(("layers", "k0", "v0")) <= set(device.files), "incomplete layer capture tensors")
                auxiliary = {name: diff(device[name], cpu[name]) for name in ("layers", "k0", "v0")}
                auxiliary["layer_rows"] = [diff(a, b) for a, b in zip(device["layers"], cpu["layers"], strict=True)]
            layer_passed = all(v["relative_l2"] <= .002 for v in auxiliary.get("layer_rows", [])) and all(
                auxiliary.get(name, {}).get("relative_l2", 0) <= .002 for name in ("k0", "v0"))
        rows.append(dict(repeat=repeat, step=step, phase=call["phase"], tensor_sha256=digest, baseline_tensor_sha256=baseline_hash,
                         cpu_archive_sha256=pins[f"reference/{oracle_call['archive']}"], cpu_comparison=comparison,
                         baseline_comparison=exact, captures=auxiliary, cpu_passed=comparison["passed"] and layer_passed))
    return rows


def verify_layer(path, case, cpu_path, cpu_run, pins):
    rows = []
    for call in case["calls"]:
        device, digest = read_tensor(path, case, f"layer-{call['repeat']:02d}.npz")
        archive = cpu_run["calls"][0]["archive"]
        with device, load_oracle(cpu_path, pins, archive) as cpu:
            result = dict(layer=diff(device["layer"], cpu["layers"][0]),
                          k0=diff(device["k0"], cpu["k0"]), v0=diff(device["v0"], cpu["v0"]))
        rows.append(dict(repeat=call["repeat"], step=0, phase="layer", tensor_sha256=digest,
                         cpu_archive_sha256=pins[f"reference/{archive}"], captures=result,
                         cpu_passed=all(t["relative_l2"] <= .002 for t in result.values())))
    return rows


def verify_mixed(path, case, cpu_path, cpu_run, cpu_b_path, pins, baseline):
    check(cpu_b_path is not None, "mixed verification requires the pinned B reference directory")
    expected_b = case["prepared"]["mixed_reference_b_pins"]
    observed_b = {key.removeprefix("reference_b/"): value for key, value in pins.items() if key.startswith("reference_b/")}
    check(expected_b == observed_b, "mixed B reference pins differ from admitted receipt")
    mixed_b = json.loads(pinned_bytes(cpu_b_path / "run.json", observed_b["run.json"]))
    check(mixed_b["weights_sha256"] == cpu_run["weights_sha256"], "mixed B weights differ from oracle A")
    refs = {"A": (cpu_path, cpu_run, pins), "B": (cpu_b_path, mixed_b, {f"reference/{k}": v for k, v in observed_b.items()})}
    rows = []
    for call in case["calls"]:
        repeat, step = call["repeat"], call["step"]
        mixed, digest = read_tensor(path, case, f"mixed-{repeat:02d}-{step:02d}.npz")
        with mixed:
            logits = mixed["logits"]
            check(len(logits) == len(call["comparison"]["lanes"]), "mixed tensor lane count mismatch")
            for i, lane in enumerate(call["comparison"]["lanes"]):
                request, serial = lane["request"], lane["serial"]
                ref_path, ref_run, ref_pins = refs[request]
                ref_call = ref_run["calls"][serial]
                check(ref_call["past"] == lane["past"] and ref_call["next_token"] == lane["token"], "mixed serial reference mismatch")
                with load_oracle(ref_path, ref_pins, ref_call["archive"]) as cpu:
                    numeric = compare_logits(logits[i:i+1], cpu["logits"], lane["token"])
                result = dict(repeat=repeat, step=step, request=request, serial=serial, lane=i, tensor_sha256=digest,
                              cpu_comparison=numeric, cpu_passed=numeric["passed"])
                if request == "A":
                    reference, base_hash = baseline[serial]
                    result.update(baseline_comparison=bitwise_logits(logits[i:i+1], reference), baseline_tensor_sha256=base_hash)
                rows.append(result)
    return rows


def verify(paths, cpu_path, baseline_path, cpu_b_path=None):
    base, = audit(baseline_path)["cases"]
    check("error" not in base and base["prepared"]["stage"] == "model", "baseline failed timing evidence audit")
    baseline = baseline_tensors(baseline_path, base)
    all_cases = []
    for path in paths:
        report = audit(path)
        check(report["cases"], f"{path} has no cases")
        for case in report["cases"]:
            record = {key: case[key] for key in ("tag", "case")}
            try:
                check("error" not in case, case.get("error"))
                stage = case["prepared"]["stage"]
                check(stage in ("layer", "model", "mixed"), "no CPU tensor oracle for this stage")
                cpu_run, pins = oracle(cpu_path, path, case)
                if stage == "model":
                    rows = verify_model(path, case, cpu_path, cpu_run, pins, base, baseline)
                elif stage == "mixed":
                    rows = verify_mixed(path, case, cpu_path, cpu_run, cpu_b_path, pins, baseline)
                else:
                    rows = verify_layer(path, case, cpu_path, cpu_run, pins)
                exact = [row["baseline_comparison"] for row in rows if "baseline_comparison" in row]
                record.update(ledger=case["ledger"], receipt_sha256=report["receipt_sha256"], stage=stage, calls=rows,
                              passed=all(row["cpu_passed"] for row in rows),
                              baseline_words_compared=sum(row["words_compared"] for row in exact) if exact else None,
                              baseline_words_different=sum(row["different_words"] for row in exact) if exact else None,
                              all_rows_both_runs=all(row["all_rows_both_runs"] for row in exact) if exact else None)
            except (ValueError, KeyError, OSError) as error:
                record.update(passed=False, error=str(error))
            all_cases.append(record)
    return all_cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--cpu-b", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--require-bitwise", action="store_true")
    args = parser.parse_args()
    cases = verify(args.receipt, args.cpu, args.baseline, args.cpu_b)
    args.json.write_text(json.dumps(cases, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    failures = [case for case in cases if not case["passed"] or (args.require_bitwise and case["stage"] in ("model", "mixed") and
                (case["baseline_words_different"] or not case["all_rows_both_runs"]))]
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
