#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure Python checks against synthetic public_pair57 archives."""

from copy import deepcopy
import hashlib
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k2rt_quality import collection as c, positions


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_bytes(c.encoded(data))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = positions

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.mode = "cpu-precision"
        role = {"executable": "a"*64, "model": "b"*64, "environment_sha256": "c"*64,
                "dependencies": ["d"*64], "backend": "cpu"}
        self.contract = {"schema": c.PRODUCER_SCHEMA, "comparison": self.mode, "corpus": self.a.CORPUS,
                         "protocol": self.a.PROTOCOL, "reducer": "e"*64, "vocabulary_sha256": "f"*64,
                         "shape": {"tokens": 14*512+7, "vocab": 4, "bos": 0, "sequence_sha256": "1"*64},
                         "arms": {"reference": role, "candidate": {**role, "model": "2"*64}},
                         "coverage": {"complete_chunks": 14, "tail_tokens": 7, "total_scored_targets": 14*255}}
        self.binding = digest(c.encoded(self.contract))
        self.shape = c.contract(self.a, self.contract)
        self.first, self.second = self.root / "first", self.root / "second"
        for folder in (self.first, self.second):
            folder.mkdir()
            save(folder / "contract.json", self.contract)
        self.main = self.fake(self.first, 1)
        self.zero = self.fake(self.second, 0)
        self.tail = self.fake(self.second, 13)

    def object(self, p):
        return self.a.read_json(p, self.a.hash_file(p))

    def fake(self, root, first):
        folder = root / f"shard-{first}"
        folder.mkdir()
        count = c.shards_for(self.shape)[first]
        table = folder / "positions.tsv"
        with table.open("wb") as out:
            out.write(self.a.HEADER)
            for chunk in range(first, first + count):
                for pos in range(256, 511):
                    ref = 1 + (chunk % 3)*0.3
                    delta, kl, agree, absmax, sq = 0, 0, 1, 0, 0
                    if chunk == 11 and pos == 400:
                        delta, kl, agree, absmax, sq = -0.5, 0.25, 0, 0.5, 0.25
                    packed = (chunk, pos, chunk*512+pos+1, ref, ref+delta, kl, agree, absmax, sq)
                    out.write(("\t".join(str(x) for x in packed) + "\n").encode("ascii"))
        stats, tab, ref, arm = self.a.read_positions(table, self.shape, first, count)
        geom = c.geometry(self.a, self.shape, first, count)
        same = first != 1
        proof = {}
        for role, nll in zip(c.ROLES, ("nll_cpu", "nll_arm"), strict=True):
            where = folder / role
            where.mkdir()
            ppl = f'{math.exp(stats[nll]/(255*count)):.4f}'
            (where / "out").write_bytes(
                (f"perplexity: calculating over {count} chunks, n_ctx=512, batch_size=512, n_seq=1\n"
                 f"Final estimate: PPL = {ppl} +/- 0.12\n").encode("ascii"))
            (where / "err").touch()
            score = digest(f"{first}-{role if not same else 'same'}".encode("ascii"))
            proof[role] = {"score": {**geom, "score": score}, "upstream_ppl": float(ppl),
                           "elapsed_seconds": 1.0,
                           "logs": {key: self.a.hash_file(where / key) for key in ("out", "err")}}
        record = {"schema": c.SHARD_SCHEMA, "contract_sha256": self.binding, "comparison": self.mode,
                  "geometry": geom, "targets": count * 255, **proof, "score_bytes_equal": same,
                  "stats": {**stats, "table": tab, "cpu_nll": ref, "arm_nll": arm}}
        save(folder / "pair.json", record)
        return folder

    def collect(self, paths=None, pins=None):
        return c.collect(self.a, [self.first, self.second] if paths is None else paths, self.binding, pins)

    def test_multi_root_and_numeric_replay(self):
        got = self.collect()
        self.assertEqual(got, self.collect([self.second, self.first]))
        self.assertTrue(got["complete"])
        self.assertEqual(got["covered_targets"], 14*255)
        self.assertEqual(got["matching_score_shards"], [0, 13])
        self.assertEqual(got["full_metrics"]["top1_agreements"], 14*255-1)
        peak = got["full_metrics"]["extremes"]["kl"]
        self.assertEqual((peak["chunk"], peak["logit_position"], peak["global_target"]), (11, 400, 6033))
        self.assertEqual(got["full_metrics"]["kl_reference_to_candidate"], .25/(14*255))
        self.assertAlmostEqual(got["full_metrics"]["ppl_reference"],
                               math.exp(sum(1+(i%3)*.3 for i in range(14))/14))
        self.assertEqual(c.replay(self.a, got)["full_metrics"], got["full_metrics"])
        got["full_metrics"]["ppl_candidate"] = 3.0
        with self.assertRaises(ValueError):
            c.replay(self.a, got)

    def test_partial_failed_and_duplicate(self):
        missing = self.collect([self.first])
        self.assertEqual(missing["missing_shards"], [[0, 1], [13, 1]])
        self.assertIsNone(missing["full_metrics"])
        shutil.copytree(self.zero, self.first / "duplicate")
        (self.first / "duplicate").rename(self.first / "shard-0")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.collect()
        (self.tail / "failure.json").touch()
        with self.assertRaisesRegex(ValueError, "failed shard"):
            self.collect([self.second])
        (self.tail / "pair.json").unlink()
        got = self.collect([self.second])
        self.assertEqual(got["failed_or_incomplete_starts"], [13])

    def test_footers_geometry_and_order(self):
        table = self.tail / "positions.tsv"
        original = table.read_bytes()
        rows = original.splitlines(keepends=True)
        for content in (original[:-1], b"".join(rows[:1] + [rows[2], rows[1]] + rows[3:]), original + rows[-1]):
            table.write_bytes(content)
            with self.assertRaises(ValueError):
                self.collect()
        table.write_bytes(original)
        p = self.tail / "pair.json"
        obj = self.object(p)
        obj["candidate"]["score"]["sequence"] = "9"*64
        save(p, obj)
        with self.assertRaisesRegex(ValueError, "sequence"):
            self.collect()

    def test_role_log_ppl_and_independent_pins(self):
        pins = {i: self.a.hash_file(p / "pair.json") for i, p in ((0, self.zero), (1, self.main), (13, self.tail))}
        self.assertTrue(self.collect(pins=pins)["external_receipt_pins_checked"])
        with self.assertRaises(ValueError):
            self.collect(pins={**pins, 13: "0"*64})
        log = self.zero / "reference/out"
        log.write_bytes(log.read_bytes().replace(b"Final estimate: PPL = ", b"Old: "))
        with self.assertRaisesRegex(ValueError, "producer log SHA"):
            self.collect()
        log.write_bytes(b"computing over 1 chunks, n_ctx=512, batch_size=512, n_seq=1\n"
                        b"Final estimate: PPL = 9.0000 +/- 0.1\n")
        path = self.zero / "pair.json"
        record = self.object(path)
        record["reference"]["logs"]["out"] = self.a.hash_file(log)
        record["reference"]["upstream_ppl"] = 9
        save(path, record)
        with self.assertRaisesRegex(ValueError, "rounded PPL"):
            self.collect()

    def test_hash_equality_is_stronger_than_numeric_equality(self):
        path = self.zero / "pair.json"
        score = self.object(path)
        score["candidate"]["score"]["score"] = "8"*64
        score["score_bytes_equal"] = False
        save(path, score)
        result = self.collect()
        self.assertEqual(result["matching_score_shards"], [13])
        path = self.main / "pair.json"
        score = self.object(path)
        score["candidate"]["score"]["score"] = score["reference"]["score"]["score"]
        score["score_bytes_equal"] = True
        save(path, score)
        with self.assertRaisesRegex(ValueError, "same raw scores"):
            self.collect()

    def test_environment_vocab_and_modes(self):
        path = self.second / "contract.json"
        for key in ("environment_sha256", "vocabulary_sha256"):
            changed = deepcopy(self.contract)
            if key == "environment_sha256":
                changed["arms"]["candidate"][key] = "9"*64
            else:
                changed[key] = "9"*64
            save(path, changed)
            with self.assertRaisesRegex(ValueError, "contract.json SHA"):
                self.collect()
        changed = deepcopy(self.contract)
        changed["comparison"] = "same-gguf"
        with self.assertRaisesRegex(ValueError, "same-GGUF"):
            c.contract(self.a, changed)
        changed["arms"]["candidate"]["model"] = changed["arms"]["reference"]["model"]
        changed["arms"]["candidate"].update(backend="device", device="TEST0", gpu_layers=1)
        self.assertEqual(c.contract(self.a, changed).vocab, 4)
        changed["comparison"] = "cpu-precision"
        with self.assertRaisesRegex(ValueError, "CPU-precision"):
            c.contract(self.a, changed)
