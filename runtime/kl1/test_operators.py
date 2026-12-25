# SPDX-License-Identifier: Apache-2.0
"""Contract checks against public provider headers, source and closed records only."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
try:
    from examples.vision13.archive import verify_sources
finally:
    sys.path.pop(0)
api = runpy.run_path(str(HERE / "operators.py"))
inventory, supports = api["inventory"], api["supports"]


class Operators(unittest.TestCase):
    def setUp(self):
        rows = inventory()
        self.by_id = {r["impl_id"]: r for r in rows}
        self.assertEqual(len(self.by_id), len(rows))

    def test_identity(self):
        self.assertEqual({r["family"] for r in self.by_id.values()}, {"general", "vision", "llm"})
        self.assertEqual({r["state"] for r in self.by_id.values()}, {"device", "linked", "candidate"})
        for key, r in self.by_id.items():
            with self.subTest(key=key):
                for name in ("source", "header", "build"):
                    self.assertTrue((ROOT / r[name]).is_file(), r[name])
                self.assertIn(r["abi"], (ROOT / r["header"]).read_text(encoding="utf8"))
                self.assertFalse(r["price_eligible"])
                if r["state"] == "candidate":
                    self.assertIsNone(r["proof_sha256"])
                    self.assertIsNone(r["artifact_sha256"])
                    continue
                proof = (ROOT / r["evidence"]).read_bytes()
                self.assertEqual(sha256(proof).hexdigest(), r["proof_sha256"])
                self.assertIn(r["artifact_sha256"], proof.decode("utf8"))
                self.assertRegex(r["artifact_sha256"], r"^[0-9a-f]{64}$")

    def test_contracts_and_symbols(self):
        for r in self.by_id.values():
            with self.subTest(impl=r["impl_id"]):
                src = (ROOT / r["source"]).read_text(encoding="utf8")
                hdr = (ROOT / r["header"]).read_text(encoding="utf8")
                if r["impl_id"] == "kl1.pool.fc_i8":
                    # Rust generates this legacy export and Core.query from one directory.
                    directory = (ROOT / "runtime/directory.rs").read_text(encoding="utf8")
                    self.assertIn("k2rt_status " + r["abi"] + "(", hdr)
                    self.assertIn("2 " + r["abi"] + " => crate::pool::compute::bind_pool_compute_table;",
                                  directory)
                    self.assertIn("fn bind_pool_compute_table(", src)
                    self.assertIn("open: open_provider, fc_i8,", src)
                else:
                    self.assertIn(r["abi"], src)
                path, anchor = r["constraints"]["validator"].split("#")
                self.assertIn(anchor.split("::")[-1], (ROOT / path).read_text(encoding="utf8"))
                if r["version"] not in ("cli", "direct"):
                    self.assertIn("(*" + r["entry"] + ")", hdr)
                if r["selector"]:
                    self.assertIn(r["selector"] + "=", hdr)
                    self.assertIn("case " + r["selector"] + ":", (ROOT / "runtime/resident/ops.hpp").read_text())
        self.assertEqual(self.by_id["kl1.stack.short"]["entry"], "run_io")

    def test_storage_is_separate_from_math(self):
        self.assertEqual(self.by_id["kl1.tensor.linear"]["dtype"], "f32")
        self.assertEqual(self.by_id["kl1.pool.fc_i8"]["dtype"], "i8,i8->f32")
        self.assertEqual(self.by_id["kl1.stack.short"]["dtype"], "q4_0,f32->stack")
        self.assertEqual(self.by_id["kl1.kv.long"]["dtype"], "f32,f32,f32->f32")
        self.assertEqual(self.by_id["kl1.w8.gated"]["dtype"], "i8,f16->f16")
        self.assertEqual(self.by_id["kl1.vision.conv3x3"]["dtype"], "f32")
        self.assertIsNone(self.by_id["kl1.flash.row58.long"]["dtype"])
        a, b = self.by_id["kl1.dense.q4"], self.by_id["kl1.v7.host.m128n6144"]
        self.assertEqual(a["dtype"], b["dtype"])
        self.assertNotEqual(a["contract"], b["contract"])

    def test_prior_witnesses(self):
        for r in self.by_id.values():
            if r["state"] != "device":
                continue
            receipt = json.loads((ROOT / r["evidence"]).read_bytes())
            pins = {**dict(r["dependencies"]), r["artifact"]: r["artifact_sha256"]}
            if r["family"] == "vision":
                self.assertEqual(r["scope"], "model")
                self.assertEqual(len(receipt["workers"]), 4)
                for worker in receipt["workers"]:
                    self.assertEqual((worker["mode"], worker["pd"], worker["device_residual"]),
                                     ("device", 0, "separate"))
                    self.assertEqual(worker["device_ops_per_image"]["conv_bn"], 53)
                    self.assertEqual(worker["device_d2h_bytes_per_image"], 4000)
                verify_sources(receipt)
                for name, pin in pins.items():
                    self.assertEqual(pin, receipt["sources"]["lib/" + name])
            else:
                self.assertEqual((ROOT / r["evidence"]).parent, HERE / "evidence")
                b = receipt["base"]["baseline"]
                report = b["report"]
                shape = tuple(report[d] for d in "mkn")
                self.assertEqual((shape,), r["constraints"]["allowed"])
                self.assertEqual(0, report["pd"])
                self.assertTrue(report["guard_checked"])
                self.assertGreater(b["launches"], 0)
                self.assertFalse(report["stats"]["failed"])
                self.assertEqual(1, report["stats"]["weight_uploads"])
                self.assertEqual(receipt["base"]["numeric"]["cpu_comparison_words"], shape[0]*shape[2])
                self.assertFalse(receipt["deploy"])
                self.assertEqual({r["contract"]}, {v["json"]["contract"] for v in receipt["rows"]})
                for name, pin in pins.items():
                    self.assertEqual(pin, receipt["pins"]["bin/" + name])

    def test_linked_not_inherited(self):
        for width in ("short", "long"):
            row = self.by_id["kl1.stack." + width]
            b = json.loads((ROOT / row["evidence"]).read_bytes())
            self.assertEqual(b["width"], width)
            self.assertEqual(b["builds"], [row["artifact_sha256"]] * 2)
            self.assertEqual(b["mode"], "capture")
            self.assertEqual(b["image_count"], 384)
            self.assertFalse(b["deploy"] or b["device_qualified"])
            self.assertEqual(dict(row["dependencies"])["image_manifest"],
                             runpy.run_path(str(ROOT / "runtime/dense_q4/images.py"))["LIVE"])
            for item in self.by_id.values():
                if item["artifact_sha256"] == b["dense"]:
                    self.assertEqual((item["state"], item["proof_sha256"], item["dependencies"]),
                                     ("linked", row["proof_sha256"], row["dependencies"]))
        old = self.by_id["kl1.v7.host.m128n6144"]
        new = self.by_id["kl1.dense.q4"]
        self.assertNotEqual(old["artifact_sha256"], new["artifact_sha256"])
        self.assertNotEqual(dict(old["dependencies"])["libkunlunk200.so.0"],
                            dict(new["dependencies"])["libkunlunk200.so.0"])

    def test_distinct_link_revisions(self):
        self.assertEqual(inventory(), inventory(revision="guarded"))
        old = {r["impl_id"]: r for r in inventory(revision="18c6eb3")}
        self.assertEqual(old.keys(), self.by_id.keys())
        for key, current in self.by_id.items():
            prior = old[key]
            if current["state"] != "linked":
                self.assertEqual(prior, current)
                continue
            self.assertNotEqual(prior["artifact_sha256"], current["artifact_sha256"])
            self.assertNotEqual(prior["proof_sha256"], current["proof_sha256"])
            self.assertEqual(prior["dependencies"], current["dependencies"])
            old_proof = (ROOT / prior["evidence"]).read_bytes()
            self.assertEqual(sha256(old_proof).hexdigest(), prior["proof_sha256"])
            self.assertEqual(json.loads(old_proof)["dense"], prior["artifact_sha256"])
        for bad in ("", "current", "../guarded", 0, None, []):
            with self.assertRaises(ValueError):
                inventory(revision=bad)

    def test_release_links_distinguish_build_provenance(self):
        rows = inventory(revision="guarded-release")
        self.assertEqual(tuple(r["impl_id"] for r in rows),tuple(self.by_id))
        for r in rows:
            base = self.by_id[r["impl_id"]]
            if base["state"] != "linked":
                self.assertEqual(r, base)
                continue
            raw = (ROOT / r["evidence"]).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(),r["proof_sha256"])
            self.assertNotEqual(r["proof_sha256"],base["proof_sha256"])
            self.assertEqual(dict(r, proof_sha256=base["proof_sha256"], evidence=base["evidence"]), base)
            current = json.loads(raw)
            prior = json.loads((ROOT / base["evidence"]).read_bytes())
            self.assertEqual(set(current)-set(prior), {"external_sources"})
            self.assertEqual({k for k in prior if prior[k]!=current[k]}, {"linkage"})
            self.assertIn("runtime/native_arena/arena.cpp", current["external_sources"])
            self.assertEqual(current["builds"], [base["artifact_sha256"]]*2)

    def test_terminal_is_same_stack_with_separate_link_evidence(self):
        old = inventory(revision="guarded-release")
        actual = inventory(revision="model-terminal")
        for base, row in zip(old, actual, strict=True):
            if base["state"] != "linked":
                self.assertEqual(base, row)
                continue
            self.assertEqual(dict(row, evidence=base["evidence"],
                                  proof_sha256=base["proof_sha256"]), base)
            raw = (ROOT / row["evidence"]).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), row["proof_sha256"])
            previous = json.loads((ROOT / base["evidence"]).read_bytes())
            current = json.loads(raw)
            self.assertNotEqual(current["linkage"], previous["linkage"])
            self.assertEqual(dict(current, linkage=previous["linkage"]), previous)
            self.assertNotIn("policy", row)

    def test_retired_queue_revisions_are_unknown(self):
        for revision in ("qkv-diagnostic", "qkv-queue"):
            with self.subTest(revision=revision), self.assertRaisesRegex(
                    ValueError, "unknown Stack build revision"):
                inventory(revision=revision)

    def test_crossed_heads_and_ffn_width(self):
        for kind in ("short", "long"):
            for dims in ((128,16,2), (64,32,4)):
                r = self.by_id["kl1.stack." + kind]
                for m in (1, 17, 128, 129):
                    for s in (256, 512, 768, 1024):
                        for f in (5632, 6144):
                            self.assertEqual(supports(r, (*dims, m, s, f)), kind=="long" or s<=512)
                for bad in ((128,32,2,17,256,6144), (*dims,130,256,6144), (*dims,17,256,11008)):
                    self.assertFalse(supports(r, bad))
        first = self.by_id["kl1.flash.row58.short"]
        first["constraints"]["allowed"] = ()
        fresh = next(x for x in inventory() if x["impl_id"]==first["impl_id"])
        self.assertFalse(supports(fresh, (128,32,2,17,256)))

    def test_geometry(self):
        for key, good, bad in (
            ("kl1.tensor.linear", (128, 4096, 256), (65536, 32768, 128)),
            ("kl1.pool.fc_i8", (128, 4096, 256), (1, 65536, 65536)),
            ("kl1.w8.linear", (512, 2048, 131072), (513, 2048, 128)),
            ("kl1.w8.gated", (64, 2048, 6144), (1, 32768, 32768)),
            ("kl1.dense.q4", (17, 2048, 6144), (1, 2033, 256)),
            ("kl1.flash.row58.short", (128, 16, 2, 129, 512), (128, 16, 2, 1, 768)),
            ("kl1.flash.row58.long", (64, 32, 4, 129, 1024), (64, 16, 2, 129, 1024)),
            ("kl1.vision.resnet50", (1, 3, 224, 224), (2, 3, 224, 224)),
            ("kl1.vision.conv3x3", (1, 32, 320, 64, 64), (1, 65, 320, 64, 64)),
        ):
            row = self.by_id[key]
            with self.subTest(key=key):
                self.assertTrue(supports(row, good))
                self.assertTrue(supports(row, list(good)))
                for shape in (bad, good[:-1], good + (1,), (True, *good[1:]), (0, *good[1:])):
                    self.assertFalse(supports(row, shape))


if __name__ == "__main__":
    unittest.main()
