# SPDX-License-Identifier: Apache-2.0
"""Stack geometry has no SDK or compiler dependency."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.kl1 import stack_profile as sp
from runtime.kl1.operators import inventory, supports


class Profiles(unittest.TestCase):
    def test_roles(self):
        g = sp.StackGeometry(3072, 128, 16, 4, (6000, 6200))
        self.assertEqual(sp.ROLES, ("q", "k", "v", "o", "gate", "up", "down"))
        self.assertEqual(g.projections(1), ((3072, 2048), (3072, 512), (3072, 512),
                                            (2048, 3072), (3072, 6200), (3072, 6200), (6200, 3072)))
        with self.assertRaises(ValueError):
            sp.require_stack(g, edition="short", capacity=256, max_rows=1)
        for layer in (-1, True, 2):
            with self.assertRaises(ValueError):
                g.projections(layer)

    def test_generic_input(self):
        for args in ((True, 128, 16, 2, (5632,)), (2048, 128, 16, 3, (5632,)),
                     (2048, 128, 16, 0, (5632,)), (2048, 128, 16, 2, ()),
                     (2048, 128, 16, 2, [6144]), (2048, 128, 16, 2, (True,)),
                     (2048, 128, 16, 2, (6144.0,)), (2048, 1 << 31, 16, 2, (1,))):
            with self.assertRaises(ValueError):
                sp.StackGeometry(*args)

    def test_implementation_vs_inventory(self):
        lookup = {r["impl_id"]: r for r in inventory()}
        for edition in ("short", "long"):
            r = lookup["kl1.stack." + edition]
            for d, h, hk in ((64, 32, 4), (128, 16, 2), (64, 32, 2), (128, 32, 32)):
                for m in (1, 17, 128, 129, 130, True, 0):
                    for cap in (256, 512, 768, 1024, 257, 512.0):
                        g = sp.StackGeometry(d * h, d, h, hk, (6144, 5632))
                        ok = (d*h == 2048 and d*hk == 256 and type(m) is int and 1 <= m <= 129
                              and type(cap) is int and cap in (256, 512, 768, 1024)
                              and (edition == "long" or cap <= 512))
                        self.assertEqual(supports(r, (d,h,hk,m,cap,5632)), ok)
                        args = dict(edition=edition, capacity=cap, max_rows=m)
                        if ok:
                            self.assertIsNone(sp.require_stack(g, **args))
                        else:
                            with self.assertRaises(ValueError):
                                sp.require_stack(g, **args)

    def test_hidden_width_and_head_whitelist_are_independent(self):
        for args in ((128, 16, 2), (64, 32, 4)):
            width = args[0] * args[1]
            for delta in (-1, 1):
                wrong = sp.StackGeometry(width + delta, *args, (6144,))
                with self.assertRaises(ValueError):
                    sp.require_stack(wrong, edition="short", capacity=512, max_rows=1)
        # Same hidden and KV widths as a valid profile, with a different head layout.
        wrong = sp.StackGeometry(2048, 32, 64, 8, (5632,))
        with self.assertRaises(ValueError):
            sp.require_stack(wrong, edition="long", capacity=768, max_rows=129)

    def test_no_max_only_or_oversize_root(self):
        for w, layers, ed in ((2048, (4096,6144), "short"), (4096, (6144,), "short"),
                              (2048, (6144,), "other"), (2048, (6144,)*4000, "long")):
            g = sp.StackGeometry(w, 128, 16, 2, layers)
            with self.assertRaises(ValueError):
                sp.require_stack(g, edition=ed, capacity=256, max_rows=17)


if __name__ == "__main__":
    unittest.main()
