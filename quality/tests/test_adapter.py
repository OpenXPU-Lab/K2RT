# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality.adapter import replay,sha,canon


def make(root,change=None):
    cold=1024*256*22+1024+2048+45*8192
    plan=dict(prefix=1,selection=2,dirty=0,source=dict(layers=22,m=1,vocab=8,private=cold))
    def raw(x):
        return canon(x).encode()
    p=dict(plan=sha(raw(plan)),contract=sha(b"contract"),layers=22,vocab=8,prefix=1,
           selection=2,dirty=0,model=sha(b"model"),input=sha(b"input"))
    for arm in ("reference","candidate"):
        folder=root/arm
        folder.mkdir()
        def save(name,data):
            (folder/name).write_bytes(data)
            return sha(data)
        events=[[0,0,0,1,2,25,1,8192,1,1,0,0,0,1,0]]
        for i in range(12):
            if i==6:
                events.append([5,1,170])
            pos=i%6+1
            events.append([1+i//6,pos,pos,1,1,49+24*i+i//6,1,8192,1,1,1,1,8192,1,i+1])
        doc=dict(v=73,plan=plan,closed=True,events=events,model=p["model"],input=p["input"],
                 binding=[7,9,int(p["model"][:16],16),*range(1,155)],hidden_bytes=8192*12,
                 heads=12,batches=13,rows=13,emitted=12,truncations=1,revision=314,
                 uploads=154,submissions=2002,flash=286,roots=[4,4,7,0,0,0],
                 kv=[cold,286,286,292864,286,13,13,6])
        h,z=bytearray(8192*12),bytearray(8*4*12)
        if arm=="candidate" and change:
            change(doc,h,z)
        p[arm]=dict(identity=sha(arm.encode()),receipt=save("receipt.json",raw(doc)),
                    hidden=save("hidden.f32",h),scores=save("scores.f32",z))
    (root/"manifest.json").write_bytes(raw(p))
    return sha(raw(p))


class Adapter(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)
            pin=make(r)
            self.assertEqual(replay(r,pin)["returned_rows"],12)
            with self.assertRaises(ValueError):
                replay(r,sha(b"bad"))

    def test_mutations(self):
        for change in (lambda d,h,z:d["events"].pop(7),
                       lambda d,h,z:d["binding"].__setitem__(1,True),
                       lambda d,h,z:d["binding"].__setitem__(2,1),
                       lambda d,h,z:d["binding"].__setitem__(-1,1),
                       lambda d,h,z:d.update(hidden_bytes=1),
                       lambda d,h,z:d["events"][1].__setitem__(14,0),
                       lambda d,h,z:d["events"][2].__setitem__(9,True),
                       lambda d,h,z:d["kv"].__setitem__(-1,0),
                       lambda d,h,z:d.update(revision=313),
                       lambda d,h,z:d.update(closed=False),
                       lambda d,h,z:h.pop(),
                       lambda d,h,z:z.extend(b"a"),
                       lambda d,h,z:z.__setitem__(slice(0,4),b"\x00\x00\x80\x7f"),
                       lambda d,h,z:h.__setitem__(-1,128)):
            with tempfile.TemporaryDirectory() as d:
                r=Path(d)
                pin=make(r,change)
                with self.assertRaises(ValueError):
                    replay(r,pin)


if __name__=="__main__":
    unittest.main()
