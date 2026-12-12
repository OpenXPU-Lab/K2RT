from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from runtime.kv_cache.sequence import PagePool
from runtime.kv_cache.continuous import ContinuousQueue


class KVTest(unittest.TestCase):
    def test_parked_request_does_not_block_another_cache_reader(self):
        pool = PagePool(b"independent-cold-scheduling", 1, 2, 6, 2)
        queue = ContinuousQueue(pool, 2)
        queue.admit("parked", (11, 12, 13), 2)
        queue.admit("ready", (21, 22, 23), 2)
        seen = []

        def evaluate(items):
            rows = []
            for item in items:
                previous = pool.read(item.name)
                seen.append((item.name, item.position, previous))
                rows.append((item.name, bytes(item.tokens), 7))
            return rows

        queue.step(2, evaluate)
        self.assertEqual(pool.move("parked", cold=True), 2)
        queue.step(2, evaluate)
        events = queue.step(1, evaluate)
        self.assertEqual([(e["name"], e["state"], e["committed"]) for e in events],
                         [("parked", "blocked", 0), ("ready", "active", 1)])
        self.assertEqual(seen, [("parked", 0, b""), ("ready", 0, b""),
                                ("ready", 2, bytes((21, 22)))])
        self.assertEqual(queue.active["parked"].cursor, 2)

        queue.cancel("ready")
        before = list(seen)
        events = queue.step(1, evaluate)
        self.assertEqual([(e["state"], e["committed"]) for e in events], [("blocked", 0)])
        self.assertEqual(seen, before)
        self.assertEqual(pool.move("parked", cold=False), 2)
        self.assertEqual(queue.step(1, evaluate)[0]["committed"], 1)
        self.assertEqual(seen[-1], ("parked", 2, bytes((11, 12))))
        self.assertEqual(pool.read("parked"), bytes((11, 12, 13)))

    def test_request_errors_report_siblings_and_cannot_cancel_other_owner(self):
        pool=PagePool(b"shared-contract",1,2,4)
        q=ContinuousQueue(pool,2)
        pool.open("outside")
        with self.assertRaises(KeyError):q.cancel("outside")
        self.assertEqual(pool.read("outside"),b"")
        q.admit("A",(2,3),2);q.admit("B",(2,3),2)
        result=q.step(4,lambda items:[("A",b"ab",4),("B",b"XY",8)])
        self.assertEqual([r["state"] for r in result],["active","rejected"])
        self.assertEqual([r["committed"] for r in result],[2,0])
        self.assertEqual(pool.read("A"),b"ab")
        self.assertEqual(list(q.active),["A"])

    def test_context_and_early_stop(self):
        pool=PagePool(b"cpu",1,2,2)
        q=ContinuousQueue(pool,1,context_limit=3,stop_tokens=(7,))
        with self.assertRaises(ValueError):q.admit("q",(1,2),3)
        self.assertEqual(pool.snapshot()["requests"],0)
        q.admit("q",(1,2),2)
        evaluate=lambda items:[(w.name,bytes(w.tokens),7) for w in items]
        self.assertEqual(q.step(2,evaluate)[0]["state"],"active")
        self.assertEqual(q.step(2,evaluate)[0]["generated"],(7,))
        self.assertFalse(q.active)

    def test_isolated_tails_prefix_and_capacity(self):
        pool=PagePool(b"weights+codec+adapter+rope",1,4,3,1)
        self.assertEqual(pool.open("a"),0)
        pool.append("a",range(6),b"abcdef")
        self.assertEqual(pool.open("b",range(6)),4)
        pool.append("b",[9,12],b"zy")
        self.assertEqual(pool.read("a",3,6),b"def")
        self.assertEqual(pool.read("b"),b"abcdzy")
        with self.assertRaises(MemoryError):
            pool.append("b",range(10),bytes(10))
        self.assertEqual(pool.read("b"),b"abcdzy")
        with self.assertRaises(RuntimeError):pool.move("a",cold=True)
        pool.close("a");pool.close("b")
        self.assertEqual(pool.snapshot()["referenced_pages"],0)
        pool.open("c");before=pool.snapshot()
        with self.assertRaises(ValueError):pool.append("c",range(4),b"Xbcd")
        self.assertEqual(pool.snapshot(),before)

    def test_spill_and_restoration(self):
        pool=PagePool(b"fixture",2,2,2,2)
        pool.open("c");pool.append("c",[6,7,8],b"ABCDEF")
        self.assertEqual(pool.move("c",cold=True),6)
        with self.assertRaises(RuntimeError):pool.read("c")
        with self.assertRaises(RuntimeError):pool.append("c",[9],b"00")
        self.assertEqual(pool.move("c",cold=False),6)
        self.assertEqual(pool.read("c",1),b"CDEF")
        pool.move("c",cold=True);pool.close("c")
        pool.open("other");pool.append("other",[6,7],b"ABCD")
        self.assertEqual(pool.read("other"),b"ABCD")

    def test_random_chunks_and_intervals(self):
        rand=random.Random(1011)
        for n in range(1,65):
            pool=PagePool(b"fixture",3,7,12)
            data=rand.randbytes(n*3); pool.open(0);offset=0
            while offset<n:
                stop=min(n,offset+rand.randint(1,10))
                pool.append(0,range(offset,stop),data[3*offset:3*stop]);offset=stop
            for _ in range(16):
                a,b=sorted(rand.choices(range(n+1),k=2))
                self.assertEqual(pool.read(0,a,b),data[3*a:3*b])

    def test_batch_against_separate_sequences(self):
        def generate(prompts,budget,chunk):
            pool=PagePool(b"cpu-test",4,2,18)
            queue=ContinuousQueue(pool,chunk)
            for name,ids in prompts.items():queue.admit(name,ids,4)
            def evaluate(items):
                rows=[]
                for item in items:
                    old=pool.read(item.name)
                    value=int.from_bytes(old[-4:],"little")
                    data=b""
                    for token in item.tokens:
                        value=(value*73+token+1)%65521
                        data+=value.to_bytes(4,"little")
                    rows.append((item.name,data,value%251))
                return rows
            outputs={};receipts=[]
            while queue.active:
                events=queue.step(budget,evaluate)
                for row in events:
                    self.assertNotEqual(row["state"],"capacity")
                    if row["state"]=="complete":outputs[row["name"]]=row["generated"]
                receipts.append(events)
            return outputs,receipts
        prompts={"a":(4,5,6,3,8),"b":(4,5,17),"c":(1,)}
        mixed,steps=generate(prompts,5,2)
        for k,p in prompts.items():self.assertEqual(mixed[k],generate({k:p},10,9)[0][k])
        self.assertTrue(any(len({r["phase"] for r in batch})==2 for batch in steps))


if __name__=="__main__":unittest.main()
