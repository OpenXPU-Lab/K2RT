# SPDX-License-Identifier: Apache-2.0
"""Resident export fixtures and synthetic route observations, no worker."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from compiler.kl1_export import nominate_export
from compiler.platform import lower, routes
from compiler.platform.test_portfolio_routes import sample


def graph(m=32, k=896, n=4864, arena=64<<20):
    ir = dict(args=["w1.weight","w2.weight","w3.weight",None], result=8,
              dims=[[n,k],[k,n],[n,k],[m,k],[m,n],[m,n],[m,n],[m,n],[m,k]],
              nodes=[dict(op=op,x=a,w=b,y=i) for i,(op,a,b) in enumerate((
                  ("linear",3,0),("silu",4,None),("linear",3,2),
                  ("mul",5,6),("linear",7,1)),4)])
    plan = lower.allocate(ir)
    raw = (json.dumps(dict(ir=ir,allocation=plan),sort_keys=True,indent=2)+"\n").encode()
    files = {name:routes.digest(name.encode()) for name in
             ("libk2rt_tensor.so","libk2rt.so","k2rt-tensor-worker")}
    key = dict(backend="sdk",platform=dict(files=files,compiler=routes.compiler_sources()),
               reference=["f"*64]*4, program=routes.digest(raw), shape=[m,k],arena=arena,
               handles=len(plan["shapes"]),nodes=len(ir["nodes"]),budget=routes.budget(ir,plan,arena))
    return key,raw


class Export(TestCase):
    def test_public_program_and_stablehlo(self):
        # The original check compares both byte streams to the pinned export.
        from compiler.platform.verify import check_program
        _,raw = graph()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"plan.json").write_bytes(raw)
            (root/"model.mlir").write_bytes(lower.stablehlo(json.loads(raw)["ir"]).encode())
            check_program(root)

    def test_calibrated_rows_are_local_and_not_operator_prices(self):
        for m,k,n in ((32,896,4864),(5,16,32)):
            key,raw = graph(m,k,n)
            from runtime.kl1.operators import inventory
            with patch("runtime.kl1.operators.inventory",wraps=inventory) as snapshot:
                cold = nominate_export(key,raw)
            snapshot.assert_called_once_with()
            self.assertEqual(cold["decision"]["route"],"pd0")
            self.assertEqual(len(cold["calls"]),5)
            _,record = sample(export=key)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"pair.json"
                path.write_bytes(json.dumps(record).encode())
                chosen = nominate_export(key,raw,profile=path,sha256=routes.digest(path.read_bytes()))
            self.assertEqual(chosen["decision"]["route"],"rows")
            self.assertEqual(len(chosen["calls"]),10)
            self.assertNotEqual(cold["graph"],chosen["graph"])
            keys = set()
            for pd,rows in enumerate((m//2,m-m//2)):
                shard = [r for r in chosen["calls"] if r["pd"]==pd]
                self.assertEqual([r["shape"] for r in shard],
                                 [(rows,k,n),(rows,n),(rows,k,n),(rows,n),(rows,n,k)])
                self.assertEqual([r["selector"] for r in shard],["K2RT_TENSOR_"+s for s in
                                 ("LINEAR","SILU","LINEAR","MUL","LINEAR")])
                self.assertTrue(all(r["price_ns"] is None and not r["deploy"] for r in shard))
                keys.update(r["dispatch_key"] for r in shard)
            self.assertEqual(len(keys),10)

    def test_reject_identity_allocation_and_geometry_drift(self):
        key,raw = graph()
        for field in ("allocation","shape","index","operand"):
            doc = json.loads(raw)
            if field=="allocation":
                doc["allocation"]["slots"][-1] = 0
            elif field=="shape":
                doc["ir"]["dims"][4][1] += 1
            elif field=="index":
                doc["ir"]["nodes"][0]["x"] = 4
            else:
                doc["ir"]["nodes"][1]["w"] = 0
            bad = json.dumps(doc).encode()
            with self.assertRaises(ValueError):
                nominate_export(dict(key,program=routes.digest(bad)),bad)
        for draft in (dict(key,program="f"*64),dict(key,budget={}),
                      dict(key,platform=dict(key["platform"],compiler={}))):
            with self.assertRaises(ValueError):
                nominate_export(draft,raw)
        with self.assertRaises(ValueError):
            nominate_export(*graph(arena=256))

    def test_bias_unary_and_binary(self):
        dims = [(32,), (7,32), (7,32)]
        for op,b in (("relu",None),("bias",0),("add",2)):
            self.assertEqual(lower.result_shape(op,1,b,dims,{0}),(7,32))
        for op,b in (("relu",1),("bias",2),("add",0),("mul",-1),("other",None)):
            with self.assertRaises(ValueError):
                lower.result_shape(op,1,b,dims,{0})
