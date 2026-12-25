# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math
import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from k2rt_quality import compact as c
from test_selection import sample


def save(file, data):
    if type(data) is not bytes:
        data = c.canon(data).encode()
    file.write_bytes(data)
    return c.sha(data)


def short(root, mode=1, dirty=0):
    p = 17
    cold = 1024*256*22+1024+2048*p+45*8192
    plan = dict(prefix=p,selection=mode,dirty=dirty,
                source=dict(layers=22,m=p,vocab=32000,private=cold))
    model = c.MODELS["t"][1]
    ids = bytes(92)+(struct.pack("<6i",1,0,0,0,0,0) if dirty else b"")
    x = save(root/"ids",ids)
    events = []
    heads = emitted = 0
    for e in c.kv.walk(p,mode,dirty,22):
        if e["stage"]=="cut":
            events.append([5,p,e["revision"]])
            continue
        n = e["download"]//8192
        heads += int(n>0)
        emitted += n
        events.append([c.adapter.STAGES.index(e["stage"]),e["pos"],e["source"],e["width"],
                       e["mode"],e["revision"],1,e["upload"],1,1,n,int(n>0),e["download"],1,heads])
    batches = 13+12*dirty
    total = p+batches-1
    ops = 22*batches
    cuts = 1+2*dirty
    doc = dict(v=73,plan=plan,model=model,input=x,closed=True,events=events,heads=heads,
               binding=[7,9,int(model[:16],16),*range(1,155)],batches=batches,rows=total,
               emitted=emitted,hidden_bytes=emitted*8192,truncations=cuts,revision=1+24*batches+cuts,
               submissions=7*ops,uploads=154,flash=ops,roots=[4,4,7,0,0,0],
               kv=[cold,ops,ops,total*22*1024,ops,batches,total,6*cuts])
    return dict(kind="graph",identity=c.sha(b"graph"),contract=c.sha(b"test"),input=x,
                receipt=save(root/"out",doc),model=model,plan=c.sha(c.canon(plan).encode()),
                scores=save(root/"scores",bytes(128000*emitted)),
                hidden=save(root/"hidden",bytes(8192*emitted)))


class Compact(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def graph(self,pins):
        d = self.root
        return c.capture(pins,d/"out",d/"ids",d/"scores",d/"hidden")

    def reopen(self,w,name="compact"):
        d = self.root
        pin = c.publish(d/name,w)
        return c.replay(d/name,pin,d/"out",d/"ids")

    def test_short(self):
        d = self.root
        w = self.graph(short(d))
        a = self.reopen(w)
        self.assertEqual((a[1]["returned"],a[1]["targets"],len(a[2])),(13,6,7))
        self.assertAlmostEqual(a[1]["nll_sum"],6*math.log(32000))
        self.assertIsNone(a[2][22]["target"])
        with self.assertRaises(FileExistsError):
            self.reopen(w)
        with self.assertRaises(ValueError):
            c.replay(d/"compact","1"*64,d/"out",d/"ids")
        pins = short(d,0,1)
        data = bytearray((d/"scores").read_bytes())
        struct.pack_into("<f",data,16*128000+4,1.)
        pins["scores"] = save(d/"scores",bytes(data))
        b = self.reopen(self.graph(pins),"dirty")
        self.assertEqual((b[1]["returned"],b[1]["targets"]),(41,22))
        result = c.compare(a,b)
        self.assertEqual(result["score_changes"],[16])
        self.assertEqual(result["top_changes"],[16])
        self.assertEqual(result["hidden_changes"],[])
        self.assertIsNone(result["kl"])
        save(d/"one",bytes(128000))
        save(d/"one_hidden",bytes(8192))
        files = [d/"one",d/"scores"]
        pair = c.focus(a,b,16,files,[d/"one_hidden",d/"hidden"])
        self.assertGreater(pair["scores"]["kl"],0)
        self.assertEqual(pair["hidden"]["words"],0)
        with self.assertRaisesRegex(ValueError,"selected row digest"):
            c.focus(a,b,16,[d/"one"]*2)
        with self.assertRaises(ValueError):
            c.focus(a,b,15,files)

    def test_negative(self):
        d = self.root
        pins = short(d)
        w = self.graph(pins)
        for j,change in enumerate((dict(pos=True),dict(target=1),dict(stage="dirty"),
                                    dict(top=32000),dict(nll=-1.0))):
            old = w["rows"][0]
            w["rows"][0] = dict(old,**change)
            with self.assertRaises(ValueError):
                self.reopen(w,str(j))
            w["rows"][0] = old
        for key,value in (("hidden",c.sha(b"other")),("scores",c.sha(b"other")),("top",1)):
            w["rows"][-1][key] = value
            with self.assertRaises(ValueError):
                self.reopen(w,key+".bad")
            w["rows"][-1][key] = w["rows"][6][key]
        for key in ("input","receipt","plan","model","hidden","scores"):
            with self.assertRaises(ValueError):
                self.graph(dict(pins,**{key:c.sha(b"bad")}))
        for data in (bytes(1),bytes(128000*13+1),struct.pack("<f",math.nan)+bytes(128000*13-4)):
            pins["scores"] = save(d/"scores",data)
            with self.assertRaises(ValueError):
                self.graph(pins)

    def test_full_last(self):
        d = self.root
        pins = short(d)
        r = json.loads((d/"out").read_bytes())
        r["plan"]["selection"] = 3
        pins["plan"] = c.sha(c.canon(r["plan"]).encode())
        pins["program"] = c.sha(b"full last")
        r["events"][0][4] = 0
        r["events"][0][10] = 17
        r["events"][0][12] = 17*8192
        r["widths"] = [[17,1]]+[[1,1] for _ in range(12)]
        pins["receipt"] = save(d/"out",r)
        packet = self.graph(pins)
        self.assertEqual([x["pos"] for x in packet["rows"]],[16,*range(17,23),*range(17,23)])
        with self.assertRaises(ValueError):
            self.graph(dict(pins,program=c.adapter.LEGACY_PROGRAM))
        for widths in ([[1,1]]*13,[[17,17]]+[[1,1]]*12,r["widths"]+[[0,0]],None):
            pins["receipt"] = save(d/"out",dict(r,widths=widths))
            with self.assertRaises(ValueError):
                self.graph(pins)
        r["events"][0][10] = 1
        pins["receipt"] = save(d/"out",r)
        with self.assertRaises(ValueError):
            self.graph(pins)

    def test_late_waves(self):
        for cap,p in ((256,129),(512,401),(512,506)):
            events = list(c.kv.walk(p,3,1,42,capacity=cap))
            pre = [e for e in events if e["stage"]=="prefill"]
            self.assertTrue(all(e["mode"]==2 and e["download"]==0 for e in pre[:-1]))
            self.assertEqual((pre[-1]["mode"],pre[-1]["download"],c.kv.saved_rows(pre[-1])),
                             (0,8192*((p-1)%64+1),1))
            self.assertEqual(sum(map(c.kv.saved_rows,events)),25)
        with self.assertRaises(ValueError):
            list(c.kv.walk(507,3,0,42,capacity=512))

    def test_cpu(self):
        d = self.root
        a = self.reopen(self.graph(short(d)))
        data = bytes(128000)
        r = sample(17,"last",data)
        r["hashes"] = [c.sha(data)]*7
        r["sha256"] = save(d/"scores",data*7)
        save(d/"single",data)
        files = [d/"single"]*2
        self.assertEqual(c.cpu_focus(r,a,16,files)["scores"]["words"],0)
        with self.assertRaisesRegex(ValueError,"selection"):
            c.cpu_focus(sample(17,"all",data),a,16,files)
        with self.assertRaisesRegex(ValueError,"label"):
            c.cpu_focus(r,a,22,files)
        pins = dict(kind="cpu",model=r["model"],identity=c.sha(b"cpu"),contract=c.sha(b"test"),
                    receipt=save(d/"out",r),scores=r["sha256"],input=r["input"])
        w = c.capture(pins,d/"out",d/"ids",d/"scores")
        b = self.reopen(w,"cpu")
        self.assertIsNone(c.compare(a,b)["hidden_changes"])
        self.assertEqual(c.compare(a,b)["score_changes"],[])
        r["hashes"][1] = c.sha(b"stale")
        pins["receipt"] = save(d/"out",r)
        with self.assertRaisesRegex(ValueError,"CPU row"):
            c.capture(pins,d/"out",d/"ids",d/"scores")

    def test_standard_batches(self):
        d = self.root
        stamp = [0,0,2048,0,0,0,0]
        model = c.sha(b"registered")
        items = []
        with patch.dict(c.MODELS,{"l":("test",model,None,512,3,1,32,None)}):
            for j,(route,width,mode) in enumerate((("cpu",64,"all"),("plain",128,"score"),
                    ("duo",129,"score"),("project",512,"score"),("capture",1,"score"))):
                first = 0 if mode=="all" else 256
                req = [route,512,512,width,512,mode,32,4096,3,stamp,stamp]
                calls = []
                for at in range(0,512,width):
                    end = min(at+width,512)
                    calls.append([at,end-at,min(end-at,max(0,first-at)),max(end-first,0)])
                out = dict(request=req,rows=512-first,calls=calls,closed=True)
                pins = dict(kind="standard",model=model,identity=c.sha(route.encode()),
                            contract=c.sha(b"masked"),receipt=save(d/"out",out),
                            input=save(d/"ids",bytes(2048)),
                            scores=save(d/"scores",bytes(12*(512-first))))
                w = c.capture(pins,d/"out",d/"ids",d/"scores")
                items.append(self.reopen(w,str(j)))
                self.assertEqual(items[-1][1]["targets"],511-first)
                self.assertIsNone(items[-1][2][511]["target"])
                for index in (1,2,3):
                    calls[-1][index] += 1
                    with self.assertRaises(ValueError):
                        c.standard_schedule(model,out)
                    calls[-1][index] -= 1
            for other in items[1:]:
                result = c.compare(items[0],other)
                self.assertEqual((result["shared"],result["targets"]),(256,255))
                self.assertEqual(result["score_changes"],[])
