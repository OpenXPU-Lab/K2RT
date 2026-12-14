# SPDX-License-Identifier: Apache-2.0
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from smoke import EvidenceError, check_placement, main, native_result, placement, sha256


PROMPT = [
    "K200INPUT 1 450 7483 310 3444 338",
    "K200INIT backend_ms=0.100 model_ms=312.0 context_ms=2.1 ctx=256 batch=8 ubatch=8 "
    "prompt_tokens=6 positions=3 teacher_forced=0",
    "TOKENS mode=none 3681 29889 2",
    "K200PERF trial=0 pp_ms=12.0 pp_tokens=6 tg_ms=5.0 tg_steps=2 first_process_ms=12.0",
]

MIXED = [
    f"K200OP key={phase}|MUL_MAT|{device}|{dtype}|2048x1 calls={count} ms=5.0"
    for phase in ("pp", "tg") for device, dtype, count in (("KUNLUN0", "q4_0", 154), ("CPU", "q6_k", 1))
]

BRIDGE = [
    f"K2RT38_GRAPH phase={phase} device={device} op=MUL_MAT src0={dtype} m=1 k=2048 n=2048 count={count}"
    for phase in ("pp", "tg") for device, dtype, count in (("KUNLUN1", "q4_0", 154), ("CPU", "q6_k", 1))
]
DISPATCH = [
    f"K2RT38_DISPATCH phase={phase} path=stream pd=1 m=1 k=2048 n=2048 count=1"
    for phase in ("pp", "tg")
]


class SmokeEvidenceTests(unittest.TestCase):
    def test_length_and_rates(self):
        result = native_result(PROMPT, "none", 3, 256, 8, 8)
        self.assertEqual(result["generated_ids"], [3681, 29889, 2])
        self.assertEqual(result["performance"]["tg_steps"], 2)
        self.assertEqual(result["performance"]["pp_tps"], 500.0)
        self.assertEqual(result["performance"]["tg_tps"], 400.0)

    def test_first_output_has_no_decode(self):
        rows = PROMPT[:2] + ["TOKENS mode=none 2", PROMPT[3].replace("tg_ms=5.0 tg_steps=2", "tg_ms=0.0 tg_steps=0")]
        self.assertIsNone(native_result(rows, "none", 3, 256, 8, 8)["performance"]["tg_tps"])

    def test_rejects_wrong_native_result(self):
        for rows in [PROMPT[:-1], PROMPT + [PROMPT[2]],
                     PROMPT[:3] + [PROMPT[3].replace("tg_steps=2", "tg_steps=3")],
                     PROMPT[:3] + [PROMPT[3].replace("pp_ms=12.0", "pp_ms=nan")]]:
            with self.subTest(rows=rows), self.assertRaises(EvidenceError):
                native_result(rows, "none", 3, 256, 8, 8)

    def test_mixed_placement_exposes_cpu_head(self):
        proof = placement(MIXED, "off")
        self.assertEqual(proof["source"], "upstream_node_output_buffer")
        check_placement(proof, "mixed", "cpu", True, 2)
        with self.assertRaises(EvidenceError):
            check_placement(proof, "mixed", "k200", True, 2)

    def test_cpu_placement(self):
        proof = placement([line.replace("KUNLUN0", "CPU") for line in MIXED], "off")
        check_placement(proof, "cpu", "cpu", False, 2)
        with self.assertRaises(EvidenceError):
            check_placement(placement(MIXED, "off"), "cpu", "cpu", False, 2)

    def test_mixed_rejects_cpu_q4_and_wrong_pd(self):
        fallback = MIXED + ["K200OP key=pp|MUL_MAT|CPU|q4_0|2048x1 calls=1 ms=5.0"]
        with self.assertRaises(EvidenceError):
            check_placement(placement(fallback, "off"), "mixed", "cpu", True, 2)
        with self.assertRaises(EvidenceError):
            check_placement(placement(MIXED, "off"), "mixed", "cpu", True, 2, pd=1)

    def test_bridge_uses_backend_and_completed_dispatch(self):
        proof = placement(BRIDGE + DISPATCH, "route")
        self.assertEqual(proof["source"], "bridge_scheduler_backend")
        check_placement(proof, "mixed", "cpu", True, 2, pd=1, bridge="route")
        with self.assertRaises(EvidenceError):
            check_placement(placement(BRIDGE, "route"), "mixed", "cpu", True, 2, pd=1, bridge="route")

    def test_rejects_missing_or_rejected_evidence(self):
        for rows, bridge in [(MIXED, "observe"), (MIXED + ["K2RT38_REJECT reason=test"], "off"), ([], "off")]:
            with self.subTest(rows=rows), self.assertRaises(EvidenceError):
                placement(rows, bridge)

    def test_wrapper_replays_real_prompt_ids_in_separate_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            model, prompt, out = root / "model.gguf", root / "utf8.txt", root / "evidence"
            model.write_bytes(b"GGUF model placeholder for mocked process")
            prompt.write_bytes("一句话\n保留第二行".encode("utf-8"))
            argv = ["smoke.py", "--smoke", sys.executable, "--model", str(model), "--model-sha256", sha256(model),
                    "--prompt-file", str(prompt), "--output", str(out), "--mode", "mixed", "--strict-q4", "--q6", "cpu",
                    "--positions", "3", "--save-logits"]
            invocations = []

            def fake_run(command, *, env, stdout, stderr, **_kwargs):
                invocations.append(env.copy())
                self.assertEqual(command[1:4], [str(model), "none", "3"])
                stdout.write(" Paris.\n".encode())
                stderr.write(("\n".join(PROMPT + MIXED) + "\n").encode())
                if "K200_NO_DUMP" not in env:
                    Path(command[4]).write_bytes(bytes(3 * 4 * 8))
                return SimpleNamespace(returncode=0)

            console = SimpleNamespace(buffer=io.BytesIO())
            with patch.object(sys, "argv", argv), patch.object(sys, "stdout", console), \
                 patch.object(sys, "stderr", io.StringIO()), patch.dict(os.environ, {"GGML_KUNLUN_DIAGNOSTICS": "9"}), \
                 patch("smoke.subprocess.run", side_effect=fake_run):
                main()
            normal, audit = invocations
            self.assertNotIn("GGML_KUNLUN_DIAGNOSTICS", normal)
            self.assertEqual(audit["GGML_KUNLUN_DIAGNOSTICS"], "1")
            self.assertEqual(audit["K200_INPUT_IDS"], str(out / "prompt.ids"))
            self.assertEqual((out / "prompt.txt").read_bytes(), prompt.read_bytes())
            report = json.loads((out / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["audit"]["logits"]["bytes"], 96)
            self.assertNotIn("performance", report["audit"])


if __name__ == "__main__":
    unittest.main()
