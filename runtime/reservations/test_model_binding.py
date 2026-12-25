# SPDX-License-Identifier: Apache-2.0
"""Bind real Stack compiler tickets to reservation and retirement metadata."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from compiler.kl1_model_routes import bind_command
from compiler.test_model_package import LIMITS, corpus_binding, job, lower, package, retired_package
from frameworks.ggml.model.tests.test_frontend import prefill_line
from runtime.reservations.reserve import Ledger, run_model


class ModelBinding(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "ledger"
        self.ledger = Ledger(self.path)
        self.ledger.initialize(2 << 30, {0: 2 << 30})

    def binding(self, q, **kwargs):
        options = package(q, **kwargs)
        return dict(options, bdf=self.ledger.bdf, inspection=q.inspection,
                    inspected_cli=options["installed"]["k2rt-model"],
                    scores="s", hidden="h")

    def reserve(self, name, q, opts, callback):
        return run_model(self.ledger, name, q, LIMITS, page_bytes=128 << 10,
                         limit_pages=12288, margin_pages=64, inspect_free=lambda: 16000,
                         run_checked=callback, **opts)

    @staticmethod
    def proof(command):
        return dict(request=command["request"], command_sha256=command["command_sha256"],
                    closed=True, idle=True, rc=0, receipt_sha256="a"*64)

    def test_ordinary_records_original_command(self):
        q = job()
        opts = self.binding(q)
        ticket, _, _ = bind_command(q, LIMITS, **opts)

        def execute(command, *_):
            for key in ("binding_sha256", "bundle_digest", "policy", "cold_owner_required"):
                self.assertEqual(command[key], ticket[key])
            proof = self.proof(command)
            command.update(binding_sha256="c"*64, bundle_digest="d"*64,
                           cold_owner_required=True, limit_pages=1)
            return proof

        result = self.reserve("ordinary", q, opts, execute)
        self.assertEqual(result["command"]["binding_sha256"], ticket["binding_sha256"])
        self.assertEqual(result["command"]["bundle_digest"], ticket["bundle_digest"])
        self.assertFalse(result["command"]["cold_owner_required"])
        self.assertIsNone(result["command"]["policy"])
        self.assertEqual(result["command"]["limit_pages"], 12288)
        self.assertEqual(result["receipt_sha256"], "a"*64)
        with closing(sqlite3.connect(self.path)) as db:
            raw, = db.execute("SELECT proof FROM jobs WHERE request = 'ordinary'").fetchone()
        self.assertEqual(json.loads(raw), json.loads(json.dumps(result)))

    def test_trial_package_stops_before_reservation(self):
        q = job()
        for mode in ("queue", "diagnostic"):
            package_opts = retired_package(q, mode)
            opts = dict(self.binding(q), **package_opts)
            opts["inspected_cli"] = opts["installed"]["k2rt-model"]
            with self.subTest(mode=mode), patch.object(self.ledger, "_reserve") as reserve:
                with self.assertRaisesRegex(ValueError, "trial metadata"):
                    self.reserve(mode, q, opts, lambda *_: self.fail("unexpected callback"))
                reserve.assert_not_called()
        self.assertEqual(self.ledger.status()["total"], 0)

    def test_corpus_keeps_existing_callback_contract(self):
        q = lower("stack-corpus", 128)
        opts = dict(corpus_binding(q), bdf=self.ledger.bdf)
        record = self.reserve("corpus", q, opts, lambda command, *_: self.proof(command))
        self.assertIsNone(record["command"]["policy"])
        self.assertTrue(record["command"]["cold_owner_required"])
        self.assertNotIn("process_identity_sha256", record)

    def test_package_without_acceptance_header_stops_before_reservation(self):
        audit = job()
        long = lower("stack-long", 128, p=768, cap=768)
        for q, params in ((audit, {}), (long, {"edition": "long", "capabilities": ["wide1024", "wide768"]})):
            with self.subTest(params=params):
                opts = self.binding(q, hook=None, **params)
                if q is long:
                    opts.update(approval=replace(opts["approval"], capabilities=frozenset({"wide768"})),
                                observed=prefill_line(q))
                with patch.object(self.ledger, "_reserve",
                                  side_effect=AssertionError("unexpected reservation")) as reserve:
                    with self.assertRaisesRegex(ValueError, "acceptance header"):
                        self.reserve("no-hook", q, opts, lambda *_: self.fail("unexpected callback"))
                    reserve.assert_not_called()
        self.assertEqual(self.ledger.status()["total"], 0)

    def test_extended_long_keeps_existing_callback_contract(self):
        q = lower("stack-long", 128, p=768, cap=768)
        opts = self.binding(q, edition="long", capabilities=["wide1024", "wide768"])
        opts.update(approval=replace(opts["approval"], capabilities=frozenset({"wide768"})),
                    observed=prefill_line(q))
        record = self.reserve("long", q, opts, lambda command, *_: self.proof(command))
        self.assertIsNone(record["command"]["policy"])
        self.assertTrue(record["command"]["cold_owner_required"])
        self.assertNotIn("process_identity_sha256", record)

    def test_unbound_compiler_ticket_is_rejected_before_reservation(self):
        q = job()
        opts = self.binding(q)
        ticket, argv, env = bind_command(q, LIMITS, **opts)
        for field in ("binding_sha256", "bundle_digest"):
            with self.subTest(field=field), patch("compiler.kl1_model_routes.bind_command",
                    return_value=(dict(ticket, **{field: "f"*64}), argv, env)):
                with self.assertRaises(ValueError):
                    self.reserve(field, q, opts, lambda *_: self.fail("unexpected callback"))
        self.assertEqual(self.ledger.status()["total"], 0)


    def test_retired_policy_and_masks_stop_before_reservation(self):
        q = job()
        opts = self.binding(q)
        ticket, argv, env = bind_command(q, LIMITS, **opts)
        policy = dict(program_mask=0, capture_mask=0, qkv_tail="queue")
        with patch.object(self.ledger, "_reserve") as reserve:
            with patch("compiler.kl1_model_routes.bind_command",
                       return_value=(dict(ticket, policy=policy), argv, env)):
                with self.assertRaisesRegex(ValueError, "invalid Stack owner policy"):
                    self.reserve("policy", q, opts, lambda *_: self.fail("unexpected callback"))
            with self.assertRaisesRegex(ValueError, "trial masks"):
                self.reserve("masks", q, opts | dict(masks=(0, 0)),
                             lambda *_: self.fail("unexpected callback"))
            reserve.assert_not_called()
        self.assertEqual(self.ledger.status()["total"], 0)
