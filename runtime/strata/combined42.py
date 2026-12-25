# SPDX-License-Identifier: Apache-2.0
"""Run multiple real Strata workloads on one owned server pair and replay their evidence."""

import argparse
import sys
import hashlib
from pathlib import Path
import time

if __package__:
    from .measure41 import EXTENDED, load, load_run, run_suite, save
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from measure41 import EXTENDED, load, load_run, run_suite, save


SUITES = ("steady", "multi", "sustain", "ladder")
DEFAULT_SUITES = SUITES[:3]
LOGS = ("bridge.log", "llama-server.log", "strata-server.log")
QUALITY = {"early_eos", "insufficient_content", "boundary_answer_mismatch"}
WORKLOAD = {"prompt_length_mismatch", "cache_reuse_mismatch"}
BUDGET = {"suite_deadline", "planning_deadline", "not_started_deadline"}
NONFATAL = {"completed", "quality_not_met", "workload_not_met", "budget_exhausted"}


def suite_options(args, name):
    if name == "sustain":
        return {"suite_timeout_s": args.suite_timeout, "sustain_limits": args.sustain_limits, "plan_schema": 1}
    if name == "ladder":
        return {"suite_timeout_s": args.suite_timeout, "ladder_targets": args.ladder_targets,
                "ladder_max_new": args.ladder_max_new, "prefix_reuse_enabled": args.reuse_prefix, "plan_schema": 1}
    return {"suite_timeout_s": args.suite_timeout}


def size(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def log_range(source, start, count, target=None):
    digest = hashlib.sha256()
    if count == 0 and not source.exists():
        return digest.hexdigest()
    with source.open("rb") as stream:
        stream.seek(start)
        remaining = count
        while remaining:
            data = stream.read(min(remaining, 1024 * 1024))
            if not data:
                raise ValueError(f"truncated resident source {source}")
            digest.update(data)
            if target is not None:
                target.write(data)
            remaining -= len(data)
    return digest.hexdigest()


def archive_logs(service, destination, offsets):
    destination.mkdir()
    config = (service / "bridge.json").read_bytes()
    (destination / "bridge.json").write_bytes(config)
    evidence = {"bridge_config_sha256": hashlib.sha256(config).hexdigest(), "logs": {}}
    for name in LOGS:
        source = service / name
        start, end = offsets[name], size(source)
        if end < start:
            raise ValueError(f"resident log shrank during the suite: {source}")
        with (destination / name).open("xb") as target:
            digest = log_range(source, start, end - start, target)
        evidence["logs"][name] = {"start": start, "end": end, "sha256": digest}
    return evidence


def suite_status(path, report):
    cases = report["cases"]
    if report["suite"] not in EXTENDED:
        failure = report.get("failure")
        if failure:
            return "budget_exhausted" if failure["status"] in BUDGET else "service_or_evidence_failure"
        if any(not row["available"] for case in cases.values() for row in case["resources"]["processes"].values()):
            return "service_or_evidence_failure"
        if not cases or any(not case["contains_expected"] for case in cases.values()):
            return "quality_not_met"
        return "completed"
    statuses = {case["acceptance"] for case in cases.values()}
    failure_path = path / "planning-failure.json"
    if failure_path.is_file():
        classification = load(failure_path)["acceptance"]
        return "budget_exhausted" if classification in BUDGET else "service_or_evidence_failure"
    if statuses & {"ledger_failed", "request_failed", "resource_evidence_unavailable"}:
        return "service_or_evidence_failure"
    if statuses & BUDGET:
        return "budget_exhausted"
    if statuses & WORKLOAD:
        return "workload_not_met"
    if statuses & QUALITY:
        return "quality_not_met"
    if statuses == {"passed"}:
        return "completed"
    return "service_or_evidence_failure"


def execute(run, args, receipt, model, frontend_paths, check_owned):
    service = run / "service"
    suites = run / "suites"
    suites.mkdir()
    deadline_ns = receipt["combined_deadline_ns"]
    plan = receipt["combined_plan"]
    rows = {}
    stopped = None
    active = None
    try:
        for index, name in enumerate(plan):
            if stopped or time.monotonic_ns() >= deadline_ns:
                rows[name] = {"status": "not_started", "reason": stopped or "budget_exhausted"}
                continue
            check_owned()
            child = suites / name
            child.mkdir()
            started_ns = time.monotonic_ns()
            active = name, started_ns
            options = plan[name]
            suite_deadline_ns = min(deadline_ns, started_ns + options["suite_timeout_s"] * 10**9)
            child_receipt = {**receipt, "suite": name, "suite_options": options, "suite_start_ns": started_ns,
                             "measurement_scope": "resident-suite", "suite_index": index,
                             "suite_deadline_ns": suite_deadline_ns}
            save(child / "ready.json", child_receipt)
            offsets = {log: size(service / log) for log in LOGS}
            error = None
            try:
                run_suite(child, args.api_port, args.timeout + 30, model, child_receipt, frontend_paths,
                          service=service, absolute_deadline=suite_deadline_ns)
            except Exception as exc:
                error = exc
            evidence = archive_logs(service, child / "service", offsets)
            save(child / "suite-closed.json", {**evidence, "end_ns": time.monotonic_ns()})
            path = child / "measurements.json"
            if not path.is_file():
                failure = {"status": "attempt_failed", "error_type": type(error).__name__,
                           "error": str(error) if error is not None else "no measurement receipt"}
                save(child / "suite-failure.json", failure)
                rows[name] = {**failure, "path": f"suites/{name}", "start_ns": started_ns}
                raise RuntimeError(f"{name} produced no measurement receipt") from error
            status = suite_status(child, load(path))
            rows[name] = {"status": status, "path": f"suites/{name}", "start_ns": started_ns,
                          "suite_closed_sha256": hashlib.sha256((child / "suite-closed.json").read_bytes()).hexdigest(),
                          "measurements_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            print(f"MAIN42_SUITE {name} {status}", flush=True)
            if status not in NONFATAL or error is not None and status == "completed":
                raise RuntimeError(f"{name} failed service or measurement validation") from error
            if status == "budget_exhausted":
                stopped = status
            check_owned()
    except BaseException:
        stopped = "interrupted_or_service_failure"
        if active is not None:
            name, started_ns = active
            rows.setdefault(name, {"status": "attempt_interrupted", "path": f"suites/{name}", "start_ns": started_ns})
        raise
    finally:
        for name in plan:
            rows.setdefault(name, {"status": "not_started", "reason": stopped or "budget_exhausted"})
        status = ("failed" if stopped == "interrupted_or_service_failure" else
                  "budget_exhausted" if any(row["status"] in ("budget_exhausted", "not_started")
                                            for row in rows.values()) else "finished")
        report = {"schema": "k2rt.main42.combined.v1", "arm": receipt["arm"], "suite": "combined",
                  "suites": rows, "accepted": status == "finished" and
                                             all(row["status"] == "completed" for row in rows.values()),
                  "execution_status": status,
                  "engine_pid": receipt["engine_pid"], "api_pid": receipt["api_pid"],
                  "deadline_ns": deadline_ns, "end_ns": time.monotonic_ns()}
        save(run / "measurements.json", report)


def check_binding(child, receipt, parent):
    if child.name != receipt["suite"] or child.parent.name != "suites":
        raise ValueError("resident evidence must be in the parent run's suites directory")
    root = load(parent / "ready.json")
    for key in ("engine_pid", "api_pid", "start_ns", "engine_ready_ns", "api_ready_ns", "sources",
                "combined_plan", "combined_deadline_ns"):
        if receipt[key] != root[key]:
            raise ValueError(f"suite changed resident service identity {key}")
    if list(root["combined_plan"])[receipt["suite_index"]] != child.name:
        raise ValueError("resident suite order differs from launch plan")
    if receipt["suite_options"] != root["combined_plan"][child.name]:
        raise ValueError("resident suite options differ from launch plan")
    report = load(parent / "measurements.json")
    row = report["suites"][child.name]
    closed_path = child / "suite-closed.json"
    for path, key in ((closed_path, "suite_closed_sha256"), (child / "measurements.json", "measurements_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
            raise ValueError(f"combined index hash mismatch for {path.name}")
    evidence = load(closed_path)
    if (evidence["end_ns"] < receipt["suite_start_ns"] or row["start_ns"] != receipt["suite_start_ns"]
            or row["path"] != f"suites/{child.name}"):
        raise ValueError("resident suite timestamps or path differ")
    for copied in (child / "service/bridge.json", parent / "service/bridge.json"):
        if hashlib.sha256(copied.read_bytes()).hexdigest() != evidence["bridge_config_sha256"]:
            raise ValueError("resident bridge configuration mismatch")
    if tuple(evidence["logs"]) != LOGS:
        raise ValueError("incomplete resident log range manifest")
    for name, entry in evidence["logs"].items():
        start, end = entry["start"], entry["end"]
        archived = child / "service" / name
        if not 0 <= start <= end or size(archived) != end - start:
            raise ValueError("resident log length mismatch")
        for source, offset in ((archived, 0), (parent / "service" / name, start)):
            if log_range(source, offset, end - start) != entry["sha256"]:
                raise ValueError(f"resident log mismatch for {name}")


def replay(run):
    root = load(run / "ready.json")
    merged = load(run / "measurements.json")
    if merged["schema"] != "k2rt.main42.combined.v1" or list(merged["suites"]) != list(root["combined_plan"]):
        raise ValueError("resident run plan or schema mismatch")
    closed = load(run / "closed.json")
    if ([row["pid"] for row in closed["retired"]] != [root["api_pid"], root["engine_pid"]]
            or any(row["signal_kill"] or row["exit_code"] != 0 for row in closed["retired"])):
        raise ValueError("resident run did not retire both owned processes cleanly")
    suites = {}
    for name, row in merged["suites"].items():
        if row["status"] == "not_started":
            if (run / "suites" / name).exists():
                raise ValueError(f"unstarted suite has a work directory: {name}")
            continue
        child = run / "suites" / name
        if row["status"] == "attempt_interrupted":
            if merged["execution_status"] != "failed" or not child.is_dir():
                raise ValueError(f"resident interrupted attempt mismatch for {name}")
            suites[name] = {"interrupted": True}
            continue
        if row["status"] == "attempt_failed":
            failure = load(child / "suite-failure.json")
            if any(row[key] != value for key, value in failure.items()) or (child / "measurements.json").exists():
                raise ValueError(f"resident attempted failure mismatch for {name}")
            suites[name] = {"failure": failure}
            continue
        _, report, route = load_run(child)
        if suite_status(child, report) != row["status"]:
            raise ValueError(f"resident suite classification mismatch for {name}")
        suites[name] = {"measurements": report, "route": route}
    expected_acceptance = (merged["execution_status"] == "finished"
                           and all(row["status"] == "completed" for row in merged["suites"].values()))
    if merged["accepted"] != expected_acceptance:
        raise ValueError("combined acceptance differs from child suites")
    return {"combined": merged, "closed": closed, "replayed": suites}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True, metavar="RUN")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, replay(args.replay))
