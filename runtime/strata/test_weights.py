# SPDX-License-Identifier: Apache-2.0
"""Offline receipt and role tests. No engine, model or network access."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runtime.strata import local41


class WeightReceipt(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        base = Path(work.name)
        self.model, self.ple, self.receipt = [base / name for name in ('core.gguf','ple.gguf','weights.json')]
        self.model.write_bytes(b'abc')
        self.ple.write_bytes(b'def')
        self.entries = [dict(name=p.name, bytes=p.stat().st_size, sha256=local41.sha(p))
                        for p in (self.ple,self.model)]
        self.write_receipt()

    def write_receipt(self):
        self.receipt.write_text(json.dumps(dict(files=self.entries, full_files_verified=True)), encoding='utf8')

    def validate(self, live=True):
        return local41.validate_weight_receipt(self.receipt,self.model,self.ple,live)

    def test_exact_pair(self):
        result = self.validate()
        self.assertIs(result['full_hash_checked_this_run'], True)
        self.assertEqual(result['receipt_sha256'],hashlib.sha256(self.receipt.read_bytes()).hexdigest())
        self.assertEqual([v['path'] for v in result['files']],list(map(str,(self.model,self.ple))))
        self.assertIs(self.validate(False)['full_hash_checked_this_run'], False)
        with self.assertRaises(ValueError):
            local41.validate_weight_receipt(self.receipt,self.model,self.model,True)
        self.entries.append(self.entries[0])
        self.write_receipt()
        with self.assertRaises(ValueError):
            self.validate()

    def test_explicit_native17_forces_complete_check_before_inspection(self):
        args = SimpleNamespace(model=self.model, ple=self.ple, weights_receipt=self.receipt,
                               verify_weights=False, qwen4_native17=False)
        self.assertEqual(local41.verified_inputs(args), self.validate(False))
        args.qwen4_native17 = True
        with self.assertRaisesRegex(ValueError, "original trunk and PLE"):
            local41.verified_inputs(args)
        self.model.write_bytes(b"xyz")
        with self.assertRaisesRegex(ValueError, "file SHA differs"):
            local41.verified_inputs(args)

    def test_distinct_roles_and_current_contents(self):
        self.ple.write_bytes(b'abc')
        with self.assertRaises(ValueError):
            self.validate()
        self.ple.write_bytes(b'def')
        self.entries[0]['sha256'] += ' '
        self.write_receipt()
        with self.assertRaises(ValueError):
            self.validate(False)

    def test_change_while_verifying_second_file(self):
        original = local41.sha
        def reading(item):
            if item == self.ple:
                self.model.write_bytes(b'changed')
            return original(item)
        with patch.object(local41,'sha',side_effect=reading), self.assertRaisesRegex(ValueError,'changed'):
            self.validate()
