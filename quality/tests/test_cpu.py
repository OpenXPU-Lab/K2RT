# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k2rt_quality import cpu
from k2rt_quality.integrity import sha


class Control(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        info = b"system_info: n_threads = 4 (n_threads_batch = 4) / 8 | fixture"
        loader = {"cpu": "a"*64}
        patcher = patch.multiple(cpu, CPU=sha(info), LOADER=sha(cpu.encode(loader)))
        patcher.start()
        self.addCleanup(patcher.stop)
        (self.path/"out.log").write_bytes(info+b"\nover 1 chunks, n_ctx=512, batch_size=512, n_seq=1\n")
        (self.path/"err.log").write_bytes(b"Final estimate: PPL = 1.0000\n")
        self.record = dict(schema="main59-offline-cpu-shard-v1", family="l",
            model=cpu.MODELS["l"][1], corpus=cpu.MINI["corpus"], sequence=cpu.MODELS["l"][2],
            cli=cpu.TOOLS["cli"], impl=cpu.TOOLS["capture"], reduce=cpu.TOOLS["reducer"],
            first=0, blocks=1, count=255, tiny_witness_only=False, loader=loader,
            elapsed_seconds=3., score="1"*64, same_score_reference=None, nll=0., ppl=1.)

    def save(self, chunk=0, kl=0):
        data = cpu.positions.HEADER + b"".join(
            f"{chunk}\t{i}\t{chunk*512+i+1}\t0\t0\t{kl}\t1\t0\t0\n".encode()
            for i in range(256,511))
        (self.path/"positions.tsv").write_bytes(data)
        (self.path/"receipt.json").write_bytes(cpu.encode(dict(self.record,positions_sha256=sha(data))))

    def test_prefix(self):
        self.save()
        report = cpu.audit("l",[self.path])
        self.assertEqual(report["targets"],255)
        self.assertIsNone(report["full_ppl"])
        self.assertFalse(report["backend_comparison"])
        with self.assertRaises(ValueError):
            cpu.audit("l",[self.path,self.path])
        self.save(kl=1)
        with self.assertRaises(ValueError):
            cpu.audit("l",[self.path])
        self.save()
        (self.path/"err.log").write_bytes(b"offloaded 1/32 layers\nFinal estimate: PPL = 1.0000\n")
        with self.assertRaises(ValueError):
            cpu.audit("l",[self.path])

    def test_witness_is_not_a_shard(self):
        self.record.update(family="t", model=cpu.MODELS["t"][1],sequence=cpu.MODELS["t"][2],
            first=1,tiny_witness_only=True,score=cpu.TINY_REFERENCE,same_score_reference=True)
        self.save(1)
        self.assertFalse(cpu.audit("t",[self.path],tiny=True)["complete"])
        with self.assertRaises(ValueError):
            cpu.audit("t",[self.path])
