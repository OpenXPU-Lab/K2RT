# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.hpc.wide_span import span_budget
from runtime.kl1.stack_profile import StackGeometry
from runtime.dense_q4.images import inventory
from compiler.kl1_kv60 import KVLayout


def case(d, m, cap, edition="long", *, writer="f32-set-rows"):
    f, count = (6144, 42) if d == 128 else (5632, 22)
    shape = StackGeometry(2048, d, 2048//d, 256//d, (f,)*count)
    # Geometry only. Synthetic scale, epoch and value premise for host tests.
    spec = KVLayout(edition, count, cap, m, d, shape.heads, shape.kv_heads, writer, 0x3e000000)
    return span_budget(shape, spec, model_epoch=1, finite_values_proof="a"*64)


class Span(unittest.TestCase):
    def test_short_control(self):
        report = json.loads((ROOT/"runtime/kl1/evidence/stack-wide.json").read_bytes())
        for arm in report["arms"]:
            if arm["positions"] != 512:
                continue
            b = case(arm["dim"], arm["width"], 512, "short")
            self.assertEqual(b["comparison_point"], arm["commands"])
            self.assertEqual(b["slices"], arm["slices"])
            self.assertEqual([list(q["workspace"]) for q in b["waves"]], arm["samples"])
            self.assertIsNone(b["physical_upper"])

    def test_two_key_blocks(self):
        for n, m, end, t, k, mini, tiny in (
            (768,128,128,6,8,15390,8070), (768,129,123,11,16,17448,9148),
            (1024,128,128,8,12,20688,10848), (1024,129,121,15,24,23670,12410),
        ):
            for d, layers, forecast in ((64,22,tiny),(128,42,mini)):
                b = case(d,m,n)
                self.assertEqual((b["slices"],b["key_blocks"]), (t*layers,k*layers))
                self.assertEqual(b["comparison_point"], forecast)
                self.assertEqual(b["waves"][-1]["rows"], end)
                self.assertEqual(b["waves"][-1]["keys"], n)
                self.assertEqual(b["kv_written"], n*1024*layers)
                self.assertEqual(b["flash_peak"], 10616832 if d==64 else 6356992)
                self.assertEqual(b["pt_combines"] > 0, d==64)
                self.assertEqual(b["explicit"], (38*len(b["waves"])+4*t+3*k)*layers+3*len(b["waves"]))
                for q in b["waves"]:
                    s = 256*((q["pos"]+q["rows"]+255)//256)
                    self.assertEqual(q["keys"], s)
                    self.assertEqual(q["mask_start"], 4*(n-1-q["pos"]))
                    if q["rows"]==129:
                        self.assertEqual(q["mask_last_tile"], q["mask_start"]+128*8*n)
                        self.assertEqual(q["row_kernels"], 20 if s>512 else 14)

    def test_rejected_shapes(self):
        for m, n, edition in [(129,768,"short"), (128,1024,"short"), (64,1024,"long"),
                              (128,256,"long"), (130,768,"long")]:
            with self.assertRaises(ValueError):
                case(128,m,n,edition)
        with self.assertRaises(ValueError):
            case(64,129,768,writer="f16-d2d")

    def test_resident_footprint_and_programs(self):
        pins = inventory()
        for d, m, pages, pt, waits, configs, last_l3 in (
            (128,128,8968,0,8416,679,6356992), (128,129,8969,0,8710,1854,6009344),
            (64,128,4452,264,4416,359,10616832), (64,129,4453,308,4570,974,10036224),
        ):
            b = case(d,m,1024)
            self.assertEqual((b["arena_pages"], b["pt_combines"]), (pages,pt))
            self.assertEqual((b["body_waits"], b["descriptor_waits"]), (waits,configs))
            self.assertEqual(b["waves"][-1]["workspace"][-1], last_l3)
            self.assertLess(b["arena_pages"], b["retained_pages"])
            self.assertLess(b["retained_pages"], b["provision_pages"])
            self.assertEqual(len(set(b["programs"])), 16+bool(pt))
            self.assertNotIn("pp-flash-attn", b["programs"])
            for program in b["programs"]:
                for ext in (".bin", ".entry"):
                    self.assertIn("kunlun-"+program+ext, pins)

    def test_mask_causal_edge_and_split(self):
        for n in (768,1024):
            for m in (128,129):
                layout = KVLayout("long",22,n,m,64,32,4,"f32-set-rows",0x3e000000)
                for wave in case(64,m,n)["waves"]:
                    start = wave["mask_start"]//4
                    for row in range(wave["rows"]):
                        end = wave["pos"]+row
                        self.assertEqual(layout.mask_word(row,start+end), 0)
                        if end+1 < wave["keys"]:
                            self.assertEqual(layout.mask_word(row,start+end+1), 0xff800000)
                        last = layout.mask_offset+wave["mask_start"]+row*layout.mask_pitch
                        self.assertLessEqual(last+4*wave["keys"], layout.root_bytes)


if __name__ == "__main__":
    unittest.main()
