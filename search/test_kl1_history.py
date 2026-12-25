# SPDX-License-Identifier: Apache-2.0
"""Offline only. Historical observations keep their original measurement scope."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from compiler.kl1_operators import nominate
from compiler.portfolio import Limits, Op, View, digest
from runtime.kl1.operators import inventory


ROOT = Path(__file__).resolve().parents[1]


def replay(row,shape,identity,files):
    op = Op(row["op"],shape,row["dtype"],identity)
    limits = Limits(digest(files),frozenset(("pd0",*files.values())),frozenset([row["contract"]]),(1<<30,0))
    # Archived digests model the previous installation for replay only.
    return nominate(op,limits,source=View("input","host"),target=View("output","host"),
                    profile="historical",installed=files)


class Archived(TestCase):
    def test_vision_model_is_not_an_operator_measurement(self):
        from examples.vision13.report import summarize
        row, = (r for r in inventory() if r["family"]=="vision" and r["state"]=="device")
        data = (ROOT/row["evidence"]).read_bytes()
        self.assertEqual(sha256(data).hexdigest(),row["proof_sha256"])
        record = json.loads(data)
        summary = summarize(record)
        self.assertTrue(summary["top5_equal_across_workers"])
        self.assertTrue(summary["retained_logits_bitwise_equal_across_device_workers"])
        self.assertEqual([w["calls"] for w in record["workers"]],[64]*4)
        self.assertEqual([w["preprocess_overlap"] for w in record["workers"]],[False,True,True,False])
        files = {k[4:]:v for k,v in record["sources"].items() if k.startswith("lib/")}
        from examples.vision13.archive import verify_sources
        verify_sources(record)
        ticket = replay(row,(1,3,224,224),digest(record),files)
        self.assertEqual(ticket["scope"],"model")
        self.assertIsNone(ticket["price_ns"])
        self.assertEqual(ticket["entry"],"vision_run")
        with self.assertRaises(ValueError):
            replay(row,(1,3,224,224),digest(record),files|{row["artifact"]:digest("different")})

    def test_only_the_measured_jpeg_series_is_ranked(self):
        from search.vision import replay
        folder = ROOT/"examples/vision13"
        raw = (folder/"recorded-pd0-overlap.json").read_bytes()
        ranked = replay(raw)
        self.assertEqual((ranked["selected"],ranked["images"],ranked["pd"]),("overlap",64,0))
        self.assertFalse(ranked["deploy"])
        self.assertIsNone(ranked["price_ns"])
        self.assertEqual(ranked["series_ns"]["serial"],(1559132442,1561659099))
        self.assertEqual(ranked["series_ns"]["overlap"],(1169501058,1140960152))
        for invalid in (raw+b" ",(folder/"recorded-pd1-fusion.json").read_bytes(),
                       (folder/"recorded-pd0.json").read_bytes()):
            with self.assertRaises(ValueError):
                replay(invalid)

    def test_dense_three_original_host_identities(self):
        from examples.main55.replay_native import validate
        found = set()
        for row in inventory():
            if row["family"]!="llm" or row["state"]!="device" or row["entry"]!="run":
                continue
            raw = (ROOT/row["evidence"]).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(),row["proof_sha256"])
            doc = json.loads(raw)
            p,_,measurements,*_ = validate(doc)
            shape = (p.m,p.k,p.n)
            files = {name.rsplit("/",1)[-1]:h for name,h in doc["pins"].items()}
            selected = replay(row,shape,digest(p),files)
            self.assertEqual(selected["impl_id"],row["impl_id"])
            self.assertIsNone(selected["price_ns"])
            # Native55 measured the old Common. It is not the new device-input DSO.
            self.assertNotEqual(selected["artifact_digest"],measurements[0].artifact)
            found.add(shape)
        self.assertEqual(found,{(128,2048,5632),(128,2048,6144),(512,2048,6144)})

    def test_real_stack_planning_with_synthetic_context(self):
        from examples.group_search.test_group_search import describe, model
        from compiler.kl1_stack62 import ALL,LAST,NONE
        from examples.main61.block.test_kl1_block61 import fixture

        for edition,cap in (("short",512),("long",768)):
            row, = (r for r in inventory() if r["impl_id"]=="kl1.stack."+edition)
            limits = Limits("host-test",frozenset(["pd0"]),frozenset([row["contract"]]),(1<<30,0))
            block = fixture(64,ffns=(5632,6144),cap=cap)
            session = replace(model(cap=cap),block=block)
            with self.assertRaises(ValueError):
                nominate(describe(session,0,129,ALL),limits,profile="test")
            ctx = replace(block.attention.context,artifact=row["artifact_sha256"])
            attention = replace(block.attention,context=ctx)
            session = replace(session,block=replace(block,attention=attention))
            keys = set()
            for selection in (ALL,LAST,NONE):
                p = describe(session,0,129,selection)
                selected = nominate(p,limits,profile="test")
                self.assertEqual(selected["impl_id"],row["impl_id"])
                self.assertEqual(selected["layer_widths"],(5632,6144))
                self.assertIsNone(selected["price_ns"])
                keys.add(selected["dispatch_key"])
                with self.assertRaises(ValueError):
                    nominate(p,replace(limits,budget=(1,0)),profile="test")
            self.assertEqual(len(keys),3)


    def test_retired_qkv_revision_cannot_nominate_archived_implementation(self):
        row = next(r for r in inventory() if r["impl_id"] == "kl1.stack.short")
        shape = (64, 32, 4, 1, 256, 5632)
        for revision in ("qkv-diagnostic", "qkv-queue"):
            path = ROOT / f"runtime/kl1/evidence/{revision}-short.json"
            receipt = json.loads(path.read_bytes())
            artifact = receipt["dense"]
            limits = Limits("host-test", frozenset(("pd0", artifact)),
                            frozenset((row["contract"],)), (1 << 30, 0))
            request = Op(row["op"], shape, row["dtype"], artifact)
            with self.subTest(revision=revision), self.assertRaisesRegex(
                    ValueError, "unknown Stack build revision"):
                nominate(request, limits, profile="test", revision=revision,
                         impl_id=f"kl1.stack.{revision}.short",
                         source=View("input", "host"), target=View("output", "host"),
                         installed={row["artifact"]: artifact})

    def test_resident_export_preserves_graph_endpoint(self):
        from compiler.test_kl1_export import graph
        from compiler.kl1_export import nominate_export
        from search.export import replay
        archive = (ROOT/"compiler/platform/fw17-evidence.json").read_bytes()
        _,program = graph()
        result = replay(archive,program)
        self.assertEqual(set(result),{"1","4","16"})
        for entry in result.values():
            self.assertEqual(entry["decision"]["route"],"pd0")
            self.assertEqual(len(entry["calls"]),5)
            self.assertTrue(all(t["price_ns"] is None and not t["installed_match"]
                                and not t["deploy"] for t in entry["calls"]))
        with self.assertRaisesRegex(ValueError,"live platform"):
            nominate_export(json.loads(archive)["key"],program)
        for invalid,raw in ((archive+b" ",program),(archive,graph(m=17)[1])):
            with self.assertRaises(ValueError):
                replay(invalid,raw)
