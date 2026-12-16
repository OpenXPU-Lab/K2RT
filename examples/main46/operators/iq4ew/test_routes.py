"""Host tests of portfolio evidence, exact geometry and device-only lowering."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compiler import portfolio
from compiler.v04 import commands as cmd
from replay_portfolio import fixture,run
import routes


class Routes(unittest.TestCase):
    def setUp(self):
        self.d=routes.evidence()

    def inputs(self,key="qkvz"):
        row=self.d["shapes"][key]
        k,n=row["k"],row["n"]
        v,c=fixture(k,n,key,self.d)
        return k,n,row["weight_sha256"],routes.CONTRACT,v,c,self.d["images"],self.d["hardware"]

    def limits(self,hardware,peak,caps=None,contract=routes.CONTRACT):
        return portfolio.Limits(hardware,caps if caps is not None else
                routes.CAPABILITIES["A"]|routes.CAPABILITIES["B"],frozenset({contract}),peak)

    def test_default_does_not_register(self):
        reg=portfolio.Registry()
        inputs=self.inputs()
        self.assertIsNone(routes.register(reg,*inputs))
        self.assertFalse(reg._items)

    def test_two_shapes_same_window_and_real_lowering(self):
        doc=run()
        for key,result in doc.items():
            self.assertEqual(result["counts"],[2,1])
            self.assertEqual(result["symbols"],["k2rt45_iq4_activation","k2rt46_iq4_w8_ew_m1"])
            row=self.d["shapes"][key]
            for arm in ("A","B"):
                self.assertEqual(result["samples_ns"][arm],tuple(p[arm.lower()+"_core"] for p in row["pairs"]))
            reg=portfolio.Registry()
            args=self.inputs(key)
            op,hardware,peak=routes.register(reg,*args,enabled=True)
            plan=reg.choose((op,),routes.SOURCE,routes.TARGET,self.limits(hardware,peak))
            activation,ew,wait=plan.invoke()[0]
            self.assertIsInstance(wait,cmd.Wait)
            ports=args[4]["B"]
            k,n=row["k"],row["n"]
            self.assertEqual(activation.arguments,(ports["x"].view,ports["q"].view,ports["gain"].view,k))
            self.assertEqual(ew.arguments,(ports["y"].view,ports["w"].view,ports["q"].view,
                                           k,n,ports["m"].view,ports["gain"].view))
            fallback=reg.choose((op,),routes.SOURCE,routes.TARGET,
                                self.limits(hardware,peak,routes.CAPABILITIES["A"]))
            self.assertEqual([type(x) for x in fallback.invoke()[0]],[cmd.Launch]*3+[cmd.Wait])
            for limits in (self.limits(hardware,(1,0)),self.limits(hardware,peak,contract="ggml.avx2"),
                           self.limits("different device epoch",peak)):
                with self.assertRaises(ValueError):
                    reg.choose((op,),routes.SOURCE,routes.TARGET,limits)

    def test_reject_unmeasured_shape_contract_and_weights(self):
        reg=portfolio.Registry()
        args=list(self.inputs())
        for index,value in ((1,12160),(2,"0"*64),(3,"different output rounding")):
            changed=list(args)
            changed[index]=value
            with self.assertRaises(ValueError):
                routes.register(reg,*changed,enabled=True)
        with self.assertRaises(ValueError):
            routes.register(reg,*args,enabled=True,source=portfolio.View("fp32","pd0.hbm"))
        with self.assertRaises(ValueError):
            routes.register(reg,*args,enabled=True,target=portfolio.View("fp32","cpu"))
        self.assertFalse(reg._items)

    def test_atomic_reject_wrong_image_plane_alias_and_aperture(self):
        args=self.inputs()
        for mutate in ("image","plane","alias","offset"):
            reg=portfolio.Registry()
            params=list(args)
            by_arm={key:dict(row) for key,row in params[4].items()}
            params[4]=by_arm
            b=by_arm["B"]
            if mutate=="image":
                params[6]={**params[6],"ew":{**params[6]["ew"],"image_sha256":"0"*64}}
            elif mutate=="plane":
                b["m"]=replace(b["m"],sha256="0"*64)
            elif mutate=="alias":
                b["m"]=replace(b["m"],view=replace(b["m"].view,allocation=b["w"].view.allocation))
            else:
                b["m"]=replace(b["m"],view=replace(b["m"].view,offset=257))
            with self.assertRaises(ValueError):
                routes.register(reg,*params,enabled=True)
            self.assertFalse(reg._items)

    def test_evidence_tamper_rejected(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)/"evidence.json"
            p.write_text("{}")
            with self.assertRaises(ValueError):
                routes.evidence(p)


if __name__=="__main__":
    unittest.main()
