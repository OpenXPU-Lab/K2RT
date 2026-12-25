# SPDX-License-Identifier: Apache-2.0
"""Recompute the paired comparison. No SDK dependency."""
import hashlib
import json
from pathlib import Path
from statistics import median
import unittest

HERE = Path(__file__).parent


class TestGU34(unittest.TestCase):
    def test_paired_subgraph(self):
        d = json.loads((HERE / 'design.json').read_bytes())
        study = json.loads((HERE / 'gu34.json').read_bytes())
        self.assertEqual(study['shape'], [1, 3584, 18944])
        self.assertEqual(study['shape'], d['shape'])
        self.assertIsNone(study['unmodified_full_mlp_ns'])
        self.assertEqual(study['input'], d['cases']['held']['inputs']['x']['sha256'])
        for k, h in study['gold'].items():
            self.assertEqual(h, d['cases']['held']['stages'][k]['sha256'])
        for role in ('n64', 'sum', 'peak', 'main', 'residual'):
            self.assertEqual(study['loaders'][role], d['images'][role]['loader_sha256'])
        self.assertEqual([p['pd'] for p in study['timing']], [0, 1])
        for p in study['timing']:
            self.assertEqual((p['launches'], p['waits'], p['reads']), (70, 10, 280))
            self.assertEqual(len(p['samples']), 8)
            self.assertEqual(p['hbm'][1-p['pd']], 0)
            self.assertEqual(p['projection_proofs'], [r['report'] for r in study['precision']])
            for wave in range(4):
                pair = p['samples'][2*wave:2*wave+2]
                order = ['community', 'act37']
                if p['pd'] ^ (wave % 2):
                    order.reverse()
                self.assertEqual([s['graph'] for s in pair], order)
                self.assertEqual([s['position'] for s in pair], [0,1])
                self.assertEqual([s['wave'] for s in pair], [wave,wave])
                ns = {s['graph']:s['submit_to_wait_ns'] for s in pair}
                self.assertEqual(p['pairs'][wave]['community_minus_act37_us'],
                                 (ns['community']-ns['act37']) / 1000)
            a, b = [median(x['submit_to_wait_ns'] for x in p['samples'] if x['graph']==g)
                    for g in ('community', 'act37')]
            self.assertEqual(p['medians']['community']['submit_to_wait_us'], a/1000)
            self.assertEqual(p['medians']['act37']['submit_to_wait_us'], b/1000)
            self.assertEqual(p['ratio'], (a/1000)/(b/1000))

    def test_notices(self):
        expected = {'LICENSE.upstream':'5a6188205516b7179a3b8b869acaa22de1d6084f35b2cccade4225acd860966e',
                    'THIRD_PARTY.upstream.md':'8345420e65803f274c69dc26430d89ac73ed1396df534b8a1541b09ff0c78077'}
        for file, h in expected.items():
            self.assertEqual(hashlib.sha256((HERE / file).read_bytes()).hexdigest(), h)


if __name__ == '__main__':
    unittest.main()
