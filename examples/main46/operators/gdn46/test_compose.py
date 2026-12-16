# SPDX-License-Identifier: Apache-2.0
"""Put K2RT and the middle adapter on PYTHONPATH. No device needed."""
import unittest

from compiler.v04.commands import View
import compose
import dense46
import gdn_middle


def check_case(test, projection, count, unique):
    for pd in (0, 1):
        offset = 256
        views = {}
        for name, size in compose.sizes(projection, gdn_middle).items():
            views[name] = View(pd, 1, offset, size)
            offset += (size + 255) & ~255
        caps = {(pd, 1): offset}
        def make(v):
            return compose.step(projection, gdn_middle, v, caps, pd)
        ops = make(views)
        test.assertEqual(len(ops), count)
        test.assertEqual(len({op.kernel.symbol for op in ops}), unique)
        for key in views:
            v = views[key]
            for bad in (View(1-pd, 1, v.offset, v.size), View(pd, 1, v.offset+1, v.size),
                        View(pd, 1, v.offset, v.size-1), View(pd, 1, offset, v.size)):
                with test.assertRaises(ValueError):
                    make(dict(views, **{key: bad}))
        for key, other in (("next_state", "state"), ("next_history", "history"),
                           ("core", "mid"), ("y", "x")):
            with test.assertRaises(ValueError):
                make(dict(views, **{key: views[other]}))
        swapped = dict(views, state=views["next_state"], next_state=views["state"],
                       history=views["next_history"], next_history=views["history"])
        test.assertEqual(len(make(swapped)), count)


class Assembly(unittest.TestCase):
    def test_q4_q6(self):
        check_case(self, dense46, 9, 9)


if __name__ == "__main__":
    unittest.main()
