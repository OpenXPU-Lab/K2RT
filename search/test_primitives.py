# SPDX-License-Identifier: Apache-2.0
"""Portable contracts. No archived files or device packages required."""
import sqlite3
import unittest
from compiler.ir import regions, schedule
from search import cost, ledger, timing


class Contracts(unittest.TestCase):
    def test_schedule(self):
        stages = [schedule.Stage('pack',0),schedule.Stage('dot',1,(schedule.Edge(0,2,'GM'),))]
        self.assertEqual(list(schedule.pipeline(stages,2)),[(0,0,0),(1,0,1),(1,1,0),(2,1,1)])
        self.assertEqual(regions.DEVICE,schedule.Target())
        self.assertEqual(regions.REGIONS['moe'],('load','unpack','dot','combine','store'))
        self.assertEqual(regions.Fold('mask').proof(8,2),16)

    def test_journal(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        ledger.setup(db)
        node = dict(key='abc',family='v7',features=[3],rule='split',depth=0,parents=[])
        self.assertEqual(cost.rank([node],[]),['abc'])
        trial = dict(node,structure=ledger.seal(node))
        prior = ledger.seal('seed')
        row = ledger.birth(db,ledger.seal('rule'),trial,prior)
        result = dict(status='compile-rejected')
        ledger.close(db,row,result)
        self.assertEqual(list(ledger.journal(db,prior)),[(trial,result,ledger.seal([row['digest'],result]))])

    def test_effects(self):
        events = [(c,90 if c=='B' else 100) for c in 'ABBABAAB']
        values = dict(zip(('ABBA','BAAB'),timing.blocks(events),strict=True))
        self.assertEqual(timing.original_effects(events,values),values)
        with self.assertRaises(ValueError):
            timing.original_effects(events,dict(values,BAAB=0))
