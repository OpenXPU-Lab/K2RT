"""Offline regressions for the resident launcher and raw evidence replay."""

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import combined42
import local41
import measure41


HERE = Path(__file__).resolve().parent


def encode(request):
    text = request["messages"][0]["content"]
    return [ord(token[0]) for token in re.findall(r"\w+|[^\w\s]", text)]


def resources(known, _group):
    return {"ns": time.monotonic_ns(), "host_available_bytes": 100, "cgroup_v2": {},
            "processes": {name: {"pid": pid, "start_ticks": 100, "VmRSS_bytes": 1, "VmSwap_bytes": 0,
                                 "majflt": 0, "minflt": 0, "io_bytes": {"read_bytes": 0, "write_bytes": 0}}
                          for name, pid in known.items()}}


def fake_capture(service, sample, request):
    start = time.monotonic_ns()
    measure41.save(sample / "request.json", request)
    question = request["messages"][-1]["content"]
    target = request["max_tokens"]
    prompt_tokens = 36
    if "FIELD ARCHIVE" in question:
        prompt_tokens = len(encode(request))
        head_a, head_b, tail_a, tail_b = measure41.LADDER_ANSWERS[prompt_tokens]
        text = f"{head_b}, {tail_b}" if "entry B" in question else f"{head_a}, {tail_a}"
    elif "capital of France" in question:
        text = "Paris"
    elif "What country" in question:
        text = "France"
    elif "首都" in question:
        text = "北京"
    elif "哪个国家" in question:
        text = "中国"
    elif "故宫" in question:
        text = "故宫曾经是皇宫。"
    elif "sky" in question:
        text = "The sky appears blue."
    else:
        text = "Short reply"
    terminal = 0 if target > 40 else None
    ids = [42] * (1 if terminal is not None else target)
    finish = "stop" if terminal is not None else "length"
    events = [{"choices": [{"delta": {"content": text}, "finish_reason": finish}]},
              {"usage": {"completion_tokens": len(ids) + int(terminal is not None), "prompt_tokens": prompt_tokens}},
              "[DONE]"]
    trace = [{"kind": "start", "generation_ns": start + 1, "monotonic_ns": start + 1,
              "prompt_tokens": prompt_tokens, "limit": target}]
    trace += [{"kind": "token", "generation_ns": start + 1, "index": i,
               "token": token, "received_ns": start + 4 + i} for i, token in enumerate(ids, 1)]
    trace.append({"kind": "done", "generation_ns": start + 1, "monotonic_ns": start + 9 + len(ids),
                  "terminal": terminal, "tokens": ids + [terminal] if terminal is not None else ids,
                  "reused": 0, "finish": finish, "prompt_ms": 1., "predicted_ms": 2.})
    measure41.save(sample / "transport.json", {"http_status": 200, "start_ns": start, "headers_ns": start + 2})
    with (sample / "events.jsonl").open("w", encoding="utf-8") as ledger, \
            (sample / "raw.sse").open("wb") as raw, \
            (service / "bridge.log").open("a", encoding="utf-8") as bridge:
        for event in events:
            measure41.record(ledger, {"ns": start + 4, "event": event})
            wire = event if event == "[DONE]" else json.dumps(event)
            raw.write(f"data: {wire}\n\n".encode())
        for event in trace:
            bridge.write("SSE40 " + json.dumps(event) + "\n")
    measure41.save(sample / "finished.json", {"end_ns": time.monotonic_ns()})


class CombinedTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(signal, "setitimer"), "Linux wall-clock alarm")
    def test_suite_deadline_interrupts_blocking_read(self):
        started = time.monotonic()
        with self.assertRaises(measure41.SuiteDeadline), measure41.deadline_scope(0.05):
            time.sleep(1)
        self.assertLess(time.monotonic() - started, 0.8)

    def test_launch_once_continue_after_early_eos_and_replay(self):
        with tempfile.TemporaryDirectory() as root:
            workspace = Path(root)
            service_run = workspace / "run"
            profile = workspace / "profile.json"
            profile.write_bytes(b"{}")
            args = SimpleNamespace(arm="cpu", suite="combined", combined_suites=list(combined42.SUITES), timeout=10,
                                   suite_timeout=30, combined_timeout=120, startup_timeout=10, run=service_run,
                                   engine=workspace, engine_port=18300, api_port=18301, threads=4, context=768,
                                   check_only=False, model=profile, profile=profile, cache_map=None, reuse_prefix=False,
                                   sustain_limits=[128], ladder_targets=[128, 512], ladder_max_new=12,
                                   controller_window=None)
            pids = []

            def flag_files(_args, run, env, timeout=None):
                self.assertIsNotNone(timeout)
                service = run / "service"
                service.mkdir()
                measure41.save(service / "bridge.json", {"eos_ids": [0]})
                return service

            @contextmanager
            def process(argv, _cwd, _env, log, retired):
                pid = {"engine": 100, "front": 101}[argv[0]]
                pids.append(pid)
                log.write_text(f"boot {pid}\n", encoding="utf-8")
                try:
                    yield SimpleNamespace(pid=pid, poll=lambda: None)
                finally:
                    retired.append({"pid": pid, "exit_code": 0, "signal_kill": False})

            def get_json(_port, endpoint):
                if endpoint == "/props":
                    return {"total_slots": 1, "model_path": str(profile)}
                return {"data": [{"id": "test"}]}

            def capture(_port, _timeout, sample, request, prepared=False):
                self.assertTrue(prepared)
                fake_capture(service_run / "service", sample, request)

            with (patch.object(local41, "paths_and_validate", return_value=({"environment": {}}, {}, {}, {})),
                  patch.object(local41, "engine_env", return_value={}),
                  patch.object(local41, "frontend_env", return_value={"PYTHONPATH": str(workspace)}),
                  patch.object(local41, "prepare", side_effect=flag_files),
                  patch.object(local41, "commands", return_value=(["engine"], ["front"])),
                  patch.object(local41, "process", side_effect=process),
                  patch.object(local41, "mapped", return_value=[]),
                  patch.object(local41, "ready", return_value={"max_context": 768}),
                  patch.object(local41, "listener_owned", return_value=True),
                  patch.object(local41, "get_json", side_effect=get_json),
                  patch.object(local41.socket, "socket", side_effect=lambda: nullcontext(SimpleNamespace(bind=lambda _: None))),
                  patch.object(measure41, "cgroup_path", return_value=None),
                  patch.object(measure41, "resources", side_effect=resources),
                  patch.object(measure41, "deadline_scope", side_effect=lambda _: nullcontext()),
                  patch.object(measure41, "strata_encoder", return_value=encode),
                  patch.object(measure41, "capture", side_effect=capture)):
                local41.run_local(args)

            self.assertEqual(pids, [100, 101])
            report = combined42.replay(service_run)["combined"]
            self.assertEqual(report["execution_status"], "finished")
            self.assertFalse(report["accepted"])
            self.assertEqual([row["status"] for row in report["suites"].values()],
                             ["completed", "completed", "quality_not_met", "completed"])
            # A workspace checkout can also exercise its external supervisor's exact CPU exit gate.
            if (HERE.parents[1] / "live42.py").is_file():
                sys.path.insert(0, str(HERE.parents[1]))
                import live42
                cwd = Path.cwd()
                try:
                    os.chdir(workspace)
                    live42.validate("cpu", None)
                    # Verify the same root file protocol used for native owner and 16-queue closure.
                    measure41.save(workspace / "task.json", {"layers": [3, 7]})
                    with (service_run / "service/llama-server.log").open("a", encoding="utf-8") as log:
                        log.write("K41 layer=7 pd=0 status=0 launches=52 waits=4 done=1\n"
                                  "K41 layer=3 pd=1 status=0 launches=52 waits=1 done=1\n"
                                  "K41 closed=1 rc=0 pd0=1 pd1=1 launches=104 waits=5\n")
                    live42.validate("hybrid", [[52] + [0] * 7, [0] * 7 + [52]])
                finally:
                    os.chdir(cwd)
                    sys.path.pop(0)
            bridge = service_run / "suites/steady/service/bridge.log"
            bridge.write_bytes(bridge.read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError, "resident log length mismatch"):
                combined42.replay(service_run)

    def test_expired_global_budget_does_not_dispatch(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            (run / "service").mkdir()
            receipt = {"arm": "cpu", "engine_pid": 100, "api_pid": 101, "combined_deadline_ns": 1,
                       "combined_plan": {"steady": {"suite_timeout_s": 5}, "multi": {"suite_timeout_s": 5}}}
            with patch.object(combined42, "run_suite", side_effect=AssertionError("unexpected dispatch")):
                combined42.execute(run, None, receipt, "test", (), lambda: None)
            report = measure41.load(run / "measurements.json")
            self.assertEqual(report["execution_status"], "budget_exhausted")
            self.assertTrue(all(row["status"] == "not_started" for row in report["suites"].values()))

    def test_request_fault_and_early_eos_have_distinct_classifications(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            rows = {"en-128": {"acceptance": "early_eos"}, "zh-128": {"acceptance": "ledger_failed"}}
            doc = {"suite": "sustain", "cases": rows}
            self.assertEqual(combined42.suite_status(path, doc), "service_or_evidence_failure")
            rows["zh-128"]["acceptance"] = "passed"
            self.assertEqual(combined42.suite_status(path, doc), "quality_not_met")
            rows["zh-128"]["acceptance"] = "suite_deadline"
            self.assertEqual(combined42.suite_status(path, doc), "budget_exhausted")


if __name__ == "__main__":
    unittest.main()
