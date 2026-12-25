# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
import math
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from test_compact import short,save
from k2rt_quality import layer as l


class Layer(unittest.TestCase):
    def test_first_changed(self):
        for ff in (5632,6144):
            zero = bytes(4*(8*2048+3*ff))
            variant = bytearray(zero)
            offset = 5*2048+ff+3
            struct.pack_into("<f",variant,4*offset,-0.)
            diff = l.compare(zero,bytes(variant),ff,897988541)
            self.assertEqual(diff["first_word"],offset)
            self.assertEqual(diff["first_observed"]["tap"],(6,"up",ff))
            self.assertEqual(diff["first_observed"]["linf"],0)
            self.assertTrue(diff["residuals_exact"])
            struct.pack_into("<f",variant,0,1.)
            self.assertFalse(l.compare(zero,bytes(variant),ff,897988541)["residuals_exact"])
            struct.pack_into("<f",variant,0,math.nan)
            for bad in (variant,zero[:-1],zero+b"x"):
                with self.assertRaises(ValueError):
                    l.decode(bad,ff,897988541)

    def test_scale(self):
        source = [1.0]*2048
        for delta in (-1,0,1):
            bits = 0x3f800000+delta
            raw = struct.pack("<I",bits)*2048
            result = l.scale_check(source,raw,1.e-10)
            self.assertEqual(result["matches"],[f"{bits:08x}"])
        self.assertFalse(l.scale_check(source,bytes(8192),1.e-10)["matches"])

    def test_closed_arm(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            pins = short(d)
            r = json.loads((d/"out").read_bytes())
            r["plan"]["source"].update(ff=5632,eps=925353388)
            r.update(workspace=[1]*4,arena=[2,2,1],paths=[0]*8)
            report = save(d/"out",r)
            raw = bytes(133120)
            activation = save(d/"cut17.f32",raw)
            outputs = {"scores.f32":pins["scores"],"hidden.f32":pins["hidden"]}
            files = dict(outputs,out=report,**{"cut17.f32":activation})
            queue = dict(rc=0,label="n55inspect_layer_t10_graph",launches=1,files=files,
                         by_queue=[0]*7+[1])
            receipt = l.sha(b"prior")
            item = dict(tag="t10",outputs=outputs,receipt=receipt,launches=1,live=r["arena"],
                        submitted=r["submissions"],heads=r["heads"],flash=r["flash"],cuts=1,
                        events=14,stats=dict(workspace=r["workspace"]),boot="stub",report=report)
            diagnostic = dict(item,receipt=save(d/"exit.json",queue),
                              trace=dict(activation=activation,readback=len(raw),compared=receipt))
            rows = {"scores.f32":[l.sha(bytes(128000))]*13,"hidden.f32":[l.sha(bytes(8192))]*13}
            archive = dict(rows=rows,launches=1,receipt=receipt)
            def check():
                return l.arm(d,d/"ids",diagnostic,item,archive,l.sha(b"program"))
            self.assertEqual(check()["raw"],raw)
            for k,v in (("report","0"*64),("tag","t00"),("receipt","a"*64)):
                old = diagnostic[k]
                diagnostic[k]=v
                with self.assertRaises(ValueError):
                    check()
                diagnostic[k]=old
            rows["scores.f32"][-1] = l.sha(b"wrong replay")
            with self.assertRaises(ValueError):
                check()
            rows["scores.f32"][-1] = rows["scores.f32"][1]
            save(d/"cut17.f32",raw[:-1])
            with self.assertRaises(ValueError):
                check()
