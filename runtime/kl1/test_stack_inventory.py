# SPDX-License-Identifier: Apache-2.0
"""Approved package reader and explicit build policy. No SDK needed."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
api = runpy.run_path(str(HERE / "operators.py"))
inventory = api["inventory"]


class ApprovedStack(unittest.TestCase):
    driver = runpy.run_path(str(ROOT / "runtime/dense_q4/build_stack.py"))

    def receipt(self, name="model-terminal-short"):
        # Pure fixture: project public link fields into the new wire format.
        b = json.loads((HERE / "evidence" / (name + ".json")).read_bytes())
        b["linkage_schema"] = self.driver["LINKAGE"]
        b["linkage"] = self.driver["linkage_digest"](b)
        return b

    @staticmethod
    def encode(b):
        return (json.dumps(b, sort_keys=True, separators=(",", ":")) + "\n").encode()

    @staticmethod
    def load(raw):
        return api["stack_inventory"](raw, expected_sha256=sha256(raw).hexdigest())

    def test_long_prefill_observations(self):
        proof = json.loads((HERE / "evidence/stack-long.json").read_bytes())
        build = self.encode(self.receipt("model-terminal-long"))
        rows = api["stack_inventory"](build, expected_sha256=proof["build_sha256"])
        stack, = (r for r in rows if r["impl_id"] == "kl1.stack.long")
        self.assertEqual((stack["entry"], stack["version"], stack["price_eligible"]),
                         ("run_io", "1.3", False))
        self.assertEqual(proof["bundle_sha256"],
                         "1c7e7552cf5c89daf0443887206f1a7fb2df3629892a747cfc06364be68012d0")
        self.assertEqual(proof["cli_sha256"],
                         "87183f73cee9e180b38123366f0b2f305f1b59f1ba19c39efb439d08c115546a")
        for key in ("approved_for_deployment", "physical_kv_verified", "per_kernel_dispatch_verified"):
            self.assertIs(proof[key], False)
        layers = {"MiniCPM5-2B": 42, "TinyLlama": 22}
        self.assertCountEqual([(c["model"], c["length"]) for c in proof["cases"]],
                              [(m, n) for m in layers for n in (512, 768, 1024)])
        launches = 0
        for case in proof["cases"]:
            n = case["length"]
            self.assertEqual(case["matched_digests"], ["hidden", "scores"])
            self.assertEqual([r["width"] for r in case["runs"]], [128, 129])
            for run in case["runs"]:
                waves = (n + run["width"] - 1) // run["width"]
                calls = waves * layers[case["model"]]
                self.assertEqual((run["commits"], run["dense"], run["flash"]),
                                 (waves, calls * 7, calls))
                launches += run["launches"]
            if n > 512:
                from math import exp
                stats = case["cpu_to_stack"]
                self.assertEqual(stats["targets"], n - 1)
                for total, ppl in zip(stats["nll"], stats["ppl"], strict=True):
                    self.assertAlmostEqual(exp(total / (n - 1)), ppl)
        self.assertEqual(proof["launches"], [launches, 0, 0])
        self.assertEqual(launches, 149976)

    def test_one_width_at_a_time(self):
        for width in ("short", "long"):
            raw = self.encode(self.receipt("model-terminal-" + width))
            rows = self.load(raw)
            self.assertEqual(len(rows), 6)
            originals = {r["impl_id"]:r for r in inventory(revision="model-terminal")}
            for r in rows:
                old = originals[r["impl_id"]]
                self.assertEqual(r, dict(old, evidence="build.json", proof_sha256=sha256(raw).hexdigest()))
            with self.assertRaises(ValueError):
                api["stack_inventory"](raw, expected_sha256=old["proof_sha256"])

    def test_wide_observations_bind_one_ordinary_stack(self):
        raw = (HERE / "evidence/stack-wide.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         "837ae45ed5b4fb6422ce20fd32515131014dcc51b4a1871f2f76597a1e29cfdf")
        proof = json.loads(raw)
        b = self.encode(self.receipt())
        rows = api["stack_inventory"](b, expected_sha256=proof["stack_build_sha256"])
        row, = (r for r in rows if r["impl_id"] == proof["impl_id"])
        self.assertEqual((row["impl_id"], row["entry"], row["version"]),
                         ("kl1.stack.short", "run_io", "1.3"))
        self.assertEqual(proof["libraries"][row["artifact"]], row["artifact_sha256"])
        installed = dict(proof["libraries"], image_manifest=proof["image_manifest"])
        for name, digest in row["dependencies"]:
            self.assertEqual(installed[name], digest)
        for other in ("model-terminal-long", "qkv-queue-short", "qkv-diagnostic-short"):
            with self.assertRaises(ValueError):
                api["stack_inventory"](self.encode(self.receipt(other)),
                                       expected_sha256=proof["stack_build_sha256"])
        self.assertEqual((row["state"], row["price_eligible"]), ("linked", False))
        self.assertEqual(proof["limits"], dict(effective_w8_unknown=True, physical_kv=False,
                                               pool_growth_proven=False, price=None))
        self.assertIs(proof["deploy"], False)

        arms = proof["arms"]
        self.assertEqual(len(arms), 8)
        self.assertEqual({(a["dim"], a["width"], a["positions"]) for a in arms},
                         {(d, w, n) for d in (64, 128) for w in (128, 129) for n in (w, 512)})
        self.assertEqual(proof["physical"], [40508, 0, 0])
        self.assertEqual(sum(a["commands"] for a in arms), proof["physical"][0])
        for a in arms:
            d, w, n, layers = (a[k] for k in ("dim", "width", "positions", "layers"))
            waves = [min(w, n-i) for i in range(0, n, w)]
            self.assertEqual(a["uploads"], 7 * layers)
            self.assertEqual(a["flash"], layers * len(waves))
            self.assertEqual(a["submissions"], 7 * a["flash"])
            self.assertEqual(a["slices"], layers * sum((m+127)//128 for m in waves))
            self.assertEqual(len(a["samples"]), len(waves))
            for i, m in enumerate(waves):
                span = 256 if i*w + m <= 256 else 512
                axes = (d, 2048//d, 256//d, m, span, a["ff"])
                self.assertTrue(api["supports"](row, axes))
                self.assertFalse(api["supports"](row, (*axes[:4], 768, a["ff"])))
        for dim in (64, 128):
            pair = [a for a in arms if a["positions"] == 512 and a["dim"] == dim]
            self.assertEqual(pair[0]["outputs"], pair[1]["outputs"])

    def test_retired_queue_receipts_are_rejected_even_with_matching_digest(self):
        for name, pin in (
            ("qkv-diagnostic-short", "2b236ae7e00e22ec57bcfd347e9a80b7c6dbf7d203fa8bcc504b5318632f1479"),
            ("qkv-queue-short", "23c580b47d77fb6132faba8c76e37a4f5d6dff1f5b89d907bd06f640c838ed4c"),
        ):
            with self.subTest(name=name):
                archived = (HERE / "evidence" / (name + ".json")).read_bytes()
                self.assertEqual(sha256(archived).hexdigest(), pin)
                with self.assertRaises(ValueError):
                    api["stack_inventory"](archived, expected_sha256=pin)
                with self.assertRaises(ValueError):
                    self.load(self.encode(self.receipt(name)))

    def test_tampering_even_with_matching_digest(self):
        b = self.receipt()
        raw = self.encode(b)
        for bad in (raw[:-1], b" "+raw, b'{"width":"short",'+raw[1:], b"null", b"{}",
                    (HERE / "evidence/model-terminal-short.json").read_bytes()):
            with self.assertRaises(ValueError):
                self.load(bad)
        for change in (dict(width="both"), dict(builds=b["builds"][:1]), dict(linkage="1"*64),
                       dict(device_qualified=True), dict(deploy=0), dict(extra=False),
                       dict(image_manifest="0"*64), dict(mode="groups"), dict(stack_abi="1.2"),
                       dict(source_manifest="2"*64), dict(rust="3"*64),
                       dict(external_sources={}), dict(recipe="6"*64), dict(exports="4"*64),
                       dict(sdk=dict(b["sdk"], xre="5"*64)), dict(qkv_tail="queue")):
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                self.load(self.encode({**b, **change}))


if __name__ == "__main__":
    unittest.main()
