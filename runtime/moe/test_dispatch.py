import math
import unittest
from dataclasses import replace
from hashlib import sha256
if __package__:
    from .dispatch import IQ_FORMATS, CPU, POOL, IQ, I8, Expert, Endpoint, plan, gather, run, f32
else:
    from dispatch import IQ_FORMATS, CPU, POOL, IQ, I8, Expert, Endpoint, plan, gather, run, f32


def native(i):
    return Expert(i, sha256(str(i).encode()).hexdigest(), I8, 128, 128)


def topology():
    return [Endpoint(card, pd, 256000, POOL, frozenset(("h2d", "d2h")))
            for card in ("board-a", "board-b") for pd in (0, 1)]


class Dispatch(unittest.TestCase):
    def test_original_iq_tuples_and_capacity(self):
        for formats, block_bytes in zip(IQ_FORMATS, (166,178,206)):
            e = Expert(1, "a"*64, formats, 2048, 512)
            self.assertEqual(e.weight_bytes, 4096*block_bytes)
            node = Endpoint("cpu", None, e.pinned+e.scratch, CPU)
            p = plan([[(1,1.)]]*7, [e], [node])
            self.assertEqual(p.batches[0].tiles, 2)
            self.assertEqual(p.weight_h2d, 0)
            with self.assertRaises(ValueError):
                plan([[(1,1.)]], [e], [replace(node,capacity=node.capacity-1)])
            with self.assertRaises(ValueError):
                plan([[(1,1.)]], [e], topology())

    def setUp(self):
        self.experts = [native(i) for i in range(4)]
        self.nodes = topology()
        self.routes = [[(3, .75), (2, .25)], [(2, .5), (1, .5)], [(0, 1.), (3, 0.)]]

    def test_many_to_one_and_original_order(self):
        p = plan(self.routes, self.experts, self.nodes)
        self.assertEqual(len(p.batches), 4)
        self.assertEqual(len(set(b.owner for b in p.batches)), 4)
        self.assertEqual([x.expert for x in p.gather[0]], [3, 2])
        self.assertEqual([x.slot for x in p.gather[1]], [0, 1])
        self.assertEqual([x.token for b in p.batches if b.expert.id == 2 for x in b.items], [0, 1])
        out = run(p, {n.key: lambda b: [[b.expert.id + i.token] * 128 for i in b.items]
                      for n in self.nodes})
        self.assertEqual([row[0] for row in out], [2.75, 2.5, 2.0])
        self.assertEqual(p.weight_h2d, 4 * 3 * 128 * 128)
        self.assertEqual(sum(b.tiles for b in p.batches), 4)
        self.assertEqual(sum(b.fc_calls for b in p.batches), 12)
        self.assertEqual(plan(self.routes, self.experts, self.nodes[::-1]), p)

    def test_resident_over_queue_capacity_and_id(self):
        item = self.experts[3]
        warm = replace(self.nodes[-1], resident=frozenset([item.key]), queued=32)
        p = plan([[(3, 1.)]], self.experts, [self.nodes[0], warm])
        self.assertEqual(p.batches[0].owner, ('board-b', 1))
        self.assertEqual(p.weight_h2d, 0)
        required = 3 * (128 * 128 + 512 + 2 * 576) + 32 * 128 * 5 + 2 * 512 + 576
        self.assertEqual(p.peak[warm.key], required)
        with self.assertRaises(ValueError):
            plan([[(3, 1.)]], self.experts, [replace(warm, capacity=required - 1)])
        with self.assertRaises(ValueError):
            plan([[(3, 1.)]], [replace(item, digest="a"*64)], [warm])
        with self.assertRaises(ValueError):
            plan([[(3, .5), (1, .5)]], self.experts, [replace(warm, capacity=required)])
        self.assertEqual(plan([[(3, 1.)]], self.experts, [replace(warm, capacity=required)]).weight_h2d, 0)

    def test_unverified_iq_never_assigned_to_card(self):
        iq = replace(native(0), formats=IQ, hidden=2048, intermediate=512)
        host = Endpoint("cpu", None, 900000, CPU)
        for n in [self.nodes[0], replace(self.nodes[0], backend=CPU, capacity=9999999)]:
            with self.assertRaises(ValueError):
                plan([[(0, 1.)]], [iq], [n])
        p = plan([[(0, 1.)]], [iq], [host, *self.nodes])
        self.assertEqual(p.batches[0].owner, host.key)
        self.assertEqual(p.batches[0].expert.weight_bytes, 679936)
        self.assertEqual(p.weight_h2d, 0)

    def test_malformed_and_missing_paths(self):
        good = self.nodes[0]
        for broken in [replace(good, pd=True), replace(good, pd=2), replace(good, online=False),
                       replace(good, links=frozenset(["h2d"])), replace(good, capacity=0),
                       replace(good, reserved=-1), replace(good, card=""), replace(good, backend="guess")]:
            with self.assertRaises(ValueError):
                plan(self.routes, self.experts, [broken])
        for bad in [[], [[]], [[(1, .6)]], [[(1, .5), (1, .5)]], [[(True, 1.)]],
                    [[(4, 1.)]], [[(1, -1.), (2, 2.)]], [[(1, math.inf)]], [[(1, math.nan)]],
                    [[(1, True)]], [[(1, 1.)], [(2, .5), (3, .5)]]]:
            with self.assertRaises(ValueError):
                plan(bad, self.experts, self.nodes)
        for e in [replace(native(0), hidden=129), replace(native(0), formats=("I8","IQ1_S","I8")),
                  replace(native(0), digest="x")]:
            with self.assertRaises(ValueError):
                plan([[(0, 1.)]], [e], self.nodes)
        for es, ns in [(self.experts*2, self.nodes), (self.experts, self.nodes*2)]:
            with self.assertRaises(ValueError):
                plan(self.routes, es, ns)

    def test_tiles_large_and_bad_results(self):
        p = plan([[(0, 1.)]] * 65, self.experts, self.nodes)
        b, = p.batches
        self.assertEqual((b.tiles, b.fc_calls), (3, 9))
        self.assertEqual(p.weight_h2d, 49152)
        for bad in [[], [(b, [[0.]*128]*64)], [(b, [[0.]*127]*65)],
                    [(b, [[math.nan]*128]*65)], [(b, [[1e200]*128]*65)],
                    [(b, [[1.]*128]*65)]*2, [(replace(b, owner=("board-z",0)), [[0.]*128]*65)]]:
            with self.assertRaises(ValueError):
                gather(p, bad)
        with self.assertRaises(ValueError):
            run(p, {})
        with self.assertRaises(ValueError):
            f32(float("inf"))

    def test_fp32_order_and_no_renormalization(self):
        p = plan([[(2,.25),(0,.25),(1,.5)]], self.experts, self.nodes)
        values = {2: 4e12, 0: -4e12, 1: 2.}
        rows = [(b, [[values[b.expert.id]] * 128]) for b in reversed(p.batches)]
        self.assertEqual(gather(p, rows)[0], [1.] * 128)


if __name__ == "__main__":
    unittest.main()
