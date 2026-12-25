# SPDX-License-Identifier: Apache-2.0
"""Tiny split GGUF input with distinct original bytes per expert and projection."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from compiler.gguf import index
from frameworks.ggml.model.frontend import strata_inputs
from frameworks.ggml.model.tests.test_strata import pair
from runtime.strata.local41 import validate_weight_receipt
from runtime.moe.iq_gguf import GGUFExperts
from runtime.moe.iq_resident import Resident
from runtime.moe.test_iq_gather import fixture, combine, toy


class GGUFRead(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        tensors = {f'blk.{l}.ffn_{p}_exps': (22 if not l and p != 'down' else 21, 256, 256, 9)
                   for l in (0, 1) for p in ('gate', 'up', 'down')}
        pair(root, add=tensors, replace={'qwen4exp.expert_count':9,'qwen4exp.expert_used_count':8})
        path, receipt = root/'main', root/'receipt.json'
        self.desc = desc = {t.name:t for t in index.read_header(path).tensors}
        self.bank = {}
        with path.open('r+b') as stream:
            for e in range(9):
                words = []
                for i, op in enumerate(('gate', 'up', 'down')):
                    tensor = desc[f'blk.0.ffn_{op}_exps.weight']
                    block = bytes([i*10+e])*(256*(110 if i == 2 else 82))
                    stream.seek(tensor.offset + e*len(block))
                    stream.write(block)
                    words.append(block)
                self.bank[e] = (words[0]+words[1], words[2])
        pins = json.loads(receipt.read_bytes())
        for item in pins['files']:
            if item['name'] == path.name:
                item['sha256'] = sha256(path.read_bytes()).hexdigest()
        receipt.write_text(json.dumps(pins), encoding='utf8')
        actual = validate_weight_receipt(receipt, path, root/'aux', True)
        info = strata_inputs(actual)
        self.entry, self.ple = info['files']
        stream = path.open('rb')
        self.addCleanup(stream.close)
        self.fp = Mock(wraps=stream)
        self.source = GGUFExperts(self.fp, self.entry)
        self.fp.read.reset_mock()
        b, self.batch = fixture([range(8)]*5, ((0, 5),))
        inventory = tuple((e, *(sha256(d).hexdigest() for d in self.bank[e])) for e in range(8))
        self.b = replace(b, model=self.entry['sha256'], experts=9, layer=0, inventory=inventory,
                         raw_down=True)

    def test_sparse_read_and_reuse(self):
        fetch = self.source.bind(self.b)
        self.assertEqual(self.bank[7], fetch(7))
        self.fp.read.reset_mock()
        cache = Resident()
        cold = cache.replay(self.b, self.batch, fetch, toy, combine)
        self.assertEqual(cold.loads, 8)
        self.assertEqual([c.args[0] for c in self.fp.read.call_args_list], [256*82,256*82,256*110]*8)
        self.fp.read.reset_mock()
        warm = cache.replay(self.b, self.batch, self.source.bind(self.b), toy, combine)
        self.assertEqual((warm.loads, warm.y), (0, cold.y))
        self.fp.read.assert_not_called()
        # Replace expert zero by expert eight. The original cache should fetch one pair.
        changed = replace(self.batch, ids=tuple(range(1,9))*5)
        missing = (8, *(sha256(d).hexdigest() for d in self.bank[8]))
        next_binding = replace(self.b, inventory=self.b.inventory[1:]+(missing,))
        result = cache.replay(next_binding, changed, self.source.bind(next_binding), toy, combine)
        self.assertEqual((result.loads, self.fp.read.call_count), (1, 3))
        self.assertNotEqual(result.y, warm.y)
        for e in (-1, 8, True):
            with self.assertRaises(ValueError):
                fetch(e)

    def test_held_cursor_changed_before_reuse(self):
        with Path(self.entry['path']).open('ab') as stream:
            stream.write(b'x')
        with self.assertRaisesRegex(ValueError, 'changed GGUF'):
            self.source.bind(self.b)
        self.fp.read.assert_not_called()

    def test_reject_foreign_and_changed_inputs(self):
        for entry in (self.ple, dict(self.entry, inode=0), dict(self.entry, header_sha256='a'*64)):
            with self.assertRaises(ValueError):
                GGUFExperts(self.fp, entry)
        for change in (dict(layer=2), dict(layer=1), dict(raw_down=False),
                       dict(experts=8), dict(model='a'*64), dict(hidden=512)):
            with self.assertRaises(ValueError):
                self.source.bind(replace(self.b, **change))
        self.fp.read.side_effect = lambda n: bytes(n-1)
        with self.assertRaisesRegex(ValueError, 'short'):
            self.source.bind(self.b)(0)
        self.fp.read.side_effect = None
        bad = replace(self.b, inventory=((0,'a'*64,'b'*64),)+self.b.inventory[1:])
        with self.assertRaisesRegex(ValueError, 'weight integrity'):
            Resident().replay(bad, self.batch, self.source.bind(bad), toy, combine)

    def test_hint_only_next_miss_before_projection(self):
        expected = Resident().replay(self.b, self.batch, self.source.bind(self.b), toy, combine)
        self.fp.read.reset_mock()
        cache = Resident(prefetch=True)
        proposal = cache.proposal(self.b, self.batch)
        self.assertFalse(proposal['deploy'])
        self.assertNotEqual(proposal['key'], Resident().proposal(self.b, self.batch)['key'])
        events = []

        def advise(fd, start, length, flag):
            self.assertEqual((fd, flag), (self.fp.fileno(), os.POSIX_FADV_WILLNEED))
            events.append((self.fp.read.call_count, start, length))

        def project(side, e, *args):
            self.assertEqual(len(events), 3 * min(e + 1, 7))
            return toy(side, e, *args)

        def spans(e, count):
            return [(count, self.desc[f'blk.0.ffn_{op}_exps.weight'].offset + e*n, n)
                    for op, n in (('gate', 256*82), ('up', 256*82), ('down', 256*110))]

        with (patch.object(os, 'POSIX_FADV_WILLNEED', 3, create=True),
              patch.object(os, 'posix_fadvise', advise, create=True)):
            actual = cache.replay(self.b, self.batch, self.source.bind(self.b), project, combine)
            self.assertEqual(actual, expected)
            self.assertEqual(events, [span for e in range(1, 8) for span in spans(e, 3*e)])
            self.assertEqual(self.fp.read.call_count, 24)
            events.clear()
            self.fp.read.reset_mock()
            warm = cache.replay(self.b, self.batch, self.source.bind(self.b), toy, combine)
            self.assertEqual((warm.y, warm.loads, events), (expected.y, 0, []))
            self.fp.read.assert_not_called()
            # A miss with a lower ID than every hit still runs last.
            changed = replace(self.batch, ids=tuple(range(1, 9))*5)
            missing = (8, *(sha256(d).hexdigest() for d in self.bank[8]))
            small = replace(self.b, inventory=self.b.inventory[1:]+(missing,), capacity=expected.peak)
            other = Resident(prefetch=True)
            other.replay(small, changed, self.source.bind(small), toy, combine)
            events.clear()
            self.fp.read.reset_mock()
            b = replace(self.b, capacity=expected.peak)
            result = other.replay(b, self.batch, self.source.bind(b), toy, combine)
            self.assertEqual((result.y, result.loads, events), (expected.y, 1, spans(0, 0)))
            self.assertEqual(self.fp.read.call_count, 3)

    def test_repeated_top8_one_slot_and_missing_api(self):
        _, batch = fixture([tuple((i + j) % 8 for j in range(8)) for i in range(65)], ((0, 65),))
        b = replace(self.b, capacity=sum(map(len, self.bank[0])))
        cache = Resident(prefetch=True)
        with patch.object(os, 'posix_fadvise', None, create=True):
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                cache.replay(b, batch, self.source.bind(b), toy, combine)
            self.fp.read.assert_not_called()
        expected = Resident().replay(replace(b, widths=(1,)), batch, self.source.bind(b), toy, combine)
        self.fp.read.reset_mock()
        with (patch.object(os, 'POSIX_FADV_WILLNEED', 3, create=True),
              patch.object(os, 'posix_fadvise', create=True) as hint):
            result = cache.replay(b, batch, self.source.bind(b), toy, combine)
            self.assertEqual(result.y, expected.y)
            self.assertEqual(result.groups, ((1, 8), (32, 16)))
            self.assertEqual((result.loads, result.peak), (8, b.capacity))
            self.assertEqual((hint.call_count, self.fp.read.call_count), (21, 24))

    def test_hint_failure_never_retries(self):
        b = replace(self.b, capacity=sum(map(len, self.bank[0])))
        cache = Resident(prefetch=True)
        with (patch.object(os, 'POSIX_FADV_WILLNEED', 3, create=True),
              patch.object(os, 'posix_fadvise', create=True) as hint):
            with self.assertRaisesRegex(ValueError, 'binding'):
                cache.replay(b, self.batch, self.source.bind(self.b), toy, combine)
            self.fp.read.assert_not_called()
            hint.side_effect = OSError('advice failed')
            with self.assertRaisesRegex(OSError, 'advice failed'):
                cache.replay(b, self.batch, self.source.bind(b), toy, combine)
            self.assertEqual((hint.call_count, self.fp.read.call_count), (1, 3))
            hint.side_effect = None
            result = cache.replay(b, self.batch, self.source.bind(b), toy, combine)
            self.assertEqual((result.loads, result.peak), (8, b.capacity))
            fetch = self.source.bind(b)
            with Path(self.entry['path']).open('ab') as stream:
                stream.write(b'x')
            hint.reset_mock()
            with self.assertRaisesRegex(ValueError, 'changed GGUF'):
                cache.replay(b, self.batch, fetch, toy, combine)
            hint.assert_not_called()

    @unittest.skipUnless(hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_WILLNEED'),
                         'requires POSIX file advice')
    def test_file_advice(self):
        expected = Resident().replay(self.b, self.batch, self.source.bind(self.b), toy, combine)
        actual = Resident(prefetch=True).replay(self.b, self.batch, self.source.bind(self.b), toy, combine)
        self.assertEqual(actual, expected)
