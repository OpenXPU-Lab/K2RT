# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import cpu_shapes as w


class Wide(unittest.TestCase):
    def test_renderer(self):
        src=(w.HERE.parent/"native"/"cpu_block.cpp").read_bytes()
        self.assertEqual(w.sha(w.render(src)),"d97961f57c447d8a2157fd9978a20c092a859de2e0bd82cdba94926c02f57492")
        with self.assertRaises(ValueError):
            w.render(src+b" ")

    def test_widths(self):
        p=dict(model="a"*64,input="b"*64,vocab=130560)
        for mode,widths in (("ALL",[512]),("SPLIT",[64]*8),("W128",[128]*4),
                            ("W129",[129,129,129,125]),("U128",[128]*4),("U129",[129,129,129,125])):
            rows=w.expected(p,mode,"repack")
            self.assertEqual(w.verify(p,mode,"repack",rows),widths)
            self.assertEqual(rows[0]["batch"],256 if mode.startswith("U") else 512)
            self.assertEqual(rows[-1]["bytes"],267386880)
            for change in (lambda d:d[-2].update(m=127),lambda d:d[0].update(ubatch=128),
                           lambda d:d[1].update(skip=1),lambda d:d.pop(1),
                           lambda d:d[-2].update(cursor=511)):
                bad=w.expected(p,mode,"repack")
                change(bad)
                with self.assertRaises(ValueError):
                    w.verify(p,mode,"repack",bad)


if __name__=="__main__":
    unittest.main()
