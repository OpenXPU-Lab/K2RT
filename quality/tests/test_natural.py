# SPDX-License-Identifier: Apache-2.0
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import natural as n


def fixture(root,mutate=None):
    def save(path,data):
        path.write_bytes(data)
        return n.sha(data)
    p=dict(schema="natural.v1",prefix=193,limit=64,capacity=256,vocab=3,eog=[2],
           format="raw",policy="greedy-lowest-id",tokenizer=n.sha(b"words"),
           reference=n.sha(b"ref"),candidate=n.sha(b"test"))
    files={"prompt":bytes(4*193),"end":struct.pack("<i",2),"hidden":bytes(8192*2),
           "steps":struct.pack("<8i",0,192,-1,0,1,193,0,2),
           "scores":struct.pack("<6f",1,1,0,0,0,1)}
    newer=files.copy()
    if mutate:
        mutate(p,newer)
    p["prompt"]=save(root/"prompt.i32",newer["prompt"])
    r=dict(end=save(root/"end.i32",newer["end"]))
    pin=save(root/"natural.json",n.canon(p).encode())
    for arm,source in zip(n.ARMS,(files,newer)):
        folder=root/arm
        folder.mkdir()
        r[arm]=dict(plan=pin,actual=p[arm],closed=True,teacher=False,stop="eog",
                    steps=save(folder/"steps.i32",source["steps"]),
                    scores=save(folder/"scores.f32",source["scores"]),
                    hidden=save(folder/"hidden.f32",source["hidden"]))
    return pin,save(root/"binary.json",n.canon(r).encode())


def check(mutate=None):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        return n.replay(root,*fixture(root,mutate))


class Natural(unittest.TestCase):
    def test_raw(self):
        r=check()
        self.assertTrue(r["exact_scores"] and r["exact_hidden"])
        self.assertEqual(r["content_tokens"],1)
        r=check(lambda p,f:f.update(hidden=bytes(16383)+b"\x80"))
        self.assertEqual(r["first_shared_hidden_difference"],1)
        self.assertFalse(r["exact_hidden"])

    def test_faults(self):
        for mutate in (lambda p,f:p.update(prefix=194),
                       lambda p,f:p.update(limit=65),
                       lambda p,f:f.update(prompt=b"\xff"*772),
                       lambda p,f:f.update(end=bytes(4)),
                       lambda p,f:p.update(eog=[2,2]),
                       lambda p,f:f.update(steps=struct.pack("<8i",0,192,0,0,1,193,0,2)),
                       lambda p,f:f.update(steps=struct.pack("<8i",0,192,-1,0,1,193,1,2)),
                       lambda p,f:f.update(steps=f["steps"]+bytes(1)),
                       lambda p,f:f.update(hidden=bytes(8192)),
                       lambda p,f:f.update(scores=f["scores"]+bytes(12))):
            with self.assertRaises(ValueError):
                check(mutate)


if __name__=="__main__":
    unittest.main()
