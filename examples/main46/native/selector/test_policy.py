# SPDX-License-Identifier: Apache-2.0
import copy
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from native_schedule_policy import MAIN, RECIPES, inv_typed_plan, select
from selector_env import validate


def spec(recipe="rollback"):
    return {"recipe":recipe, "request":{"rows":32 if RECIPES[recipe].panel512 else 1, "visible_keys":32 if RECIPES[recipe].panel512 else 29, "physical_slots":256,
             "strict_retrieval":False, "workload":"unspecified", "native_numeric_admitted":True},
            "inventories":{recipe:{"engine":"1"*64, "provider":"2"*64, "model_receipt":"3"*64,
                 "cpu_backend":"4"*64, "native_runtime":"5"*64, "provider_config":"6"*64,
                 "typed_plan":inv_typed_plan(MAIN, RECIPES[recipe].lane302), "loaded_slots":list(RECIPES[recipe].slots or (14,14)),
                 "free_slots":[56,56], "usable_hbm":[8<<30,8<<30],
                 "resident_hbm":[3200000000,5600000000], "admitted":True}}}


class PolicyTest(unittest.TestCase):
    def test_recipes_and_fallback(self):
        for recipe in RECIPES:
            with self.subTest(recipe=recipe):
                plan=select(spec(recipe))
                self.assertEqual(plan["recipe"],recipe)
                self.assertEqual(sum(op["routed"]!="cpu" for op in plan["operators"]),17)
                if RECIPES[recipe].recurrent:
                    self.assertEqual(sum(isinstance(op["recurrent"],dict) for op in plan["operators"]),30)
        args=spec()
        args["recipe"]="auto"
        self.assertEqual(select(args)["recipe"],"rollback")
        args["request"]["native_numeric_admitted"]=False
        self.assertEqual(select(args)["engine_arm"],"cpu")
        args["request"]["native_numeric_admitted"]=True
        args["request"]["strict_retrieval"]=True
        self.assertEqual(select(args)["engine_arm"],"cpu")
        args["request"]["strict_retrieval"]=False
        args["inventories"]["rollback"]["free_slots"]=[12,32]
        self.assertEqual(select(args)["engine_arm"],"cpu")

    def test_lane_plan(self):
        args = spec("lane-512")
        args["request"].update(rows=4, visible_keys=512, physical_slots=512)
        out = select(args)
        self.assertEqual(out["native_entry"]["qsa"], "k2rt46_qsa_tile_v1")
        self.assertEqual(out["limits"]["programs"], [43, 41])
        self.assertEqual(sum(len(op["recurrent"]["commands"]) for op in out["operators"]
                             if op["recurrent"]), 302)
        for name, val in (("typed_plan", inv_typed_plan(MAIN)), ("loaded_slots", [42,40]),
                          ("free_slots", [42,41]), ("usable_hbm", [4000000000, 6240000000])):
            invalid = copy.deepcopy(args)
            invalid["inventories"]["lane-512"][name] = val
            with self.assertRaises(ValueError):
                select(invalid)
        args["request"].update(visible_keys=511)
        with self.assertRaises(ValueError):
            select(args)

    def test_invalid_compositions(self):
        tests=(
            ("request","rows",32),("request","visible_keys",128),("request","physical_slots",512),
            ("request","visible_keys",0),("request","strict_retrieval",True),
            ("request","native_numeric_admitted",False),
            ("unified","loaded_slots",[41,40]),("unified","free_slots",[41,56]),
            ("unified","usable_hbm",[5<<30,5<<30]),("unified","typed_plan","f"*64),
            ("unified","admitted",False),("request","layers",[3,28]),
            ("request","visible_keys",True),("unified","toggle_fused_E1",True))
        for scope,key,value in tests:
            with self.subTest(key=key,value=value):
                args=spec("unified")
                dst=args[scope] if scope=="request" else args["inventories"][scope]
                dst[key]=value
                with self.assertRaises(ValueError):
                    select(args)
        for recipe in ("wide-qsa","normal10","multirow-hc","unified+normal10"):
            args=spec()
            args["recipe"]=recipe
            with self.assertRaises(ValueError):
                select(args)

    def test_measured_price(self):
        args=spec("joint-gdn")
        args["recipe"]="joint-auto"
        args["inventories"].update(spec("joint-cache")["inventories"])
        with self.assertRaises(ValueError):
            select(args)
        args["request"]["workload"]="paired-short-fixture"
        plan=select(args)
        self.assertEqual(plan["recipe"],"joint-cache")
        self.assertLess(plan["cost"]["observed_pair"][1]["wall_ms"],plan["cost"]["observed_pair"][0]["wall_ms"])

        args["inventories"]["joint-cache"]["free_slots"]=[20,20]
        self.assertEqual(select(args)["recipe"],"joint-gdn")

    def test_existing_launcher_binds_receipts(self):
        with TemporaryDirectory() as location:
            d=Path(location)
            args=spec("unified")
            for key,name in (("engine","libllama.so.1"),("provider","provider.so"),("model_receipt","receipt.json"),
                             ("provider_config","model.path"),("cpu_backend","libggml-cpu.so.1"),
                             ("native_runtime","libk2rt-v04-native.so")):
                (d/name).write_bytes(key.encode())
                args["inventories"]["unified"][key]=sha256(key.encode()).hexdigest()
            plan=json.loads(json.dumps(select(args)))
            shell=SimpleNamespace(engine=d,provider=d/"provider.so",weights_receipt=d/"receipt.json",
                                  arm="hybrid",rowwise=True)
            def env():
                return {"K2RT41_LAYERS":plan["native_entry"]["layers_csv"], "K2RT41_CONFIG":str(d/"model.path")}
            effective=env()
            validate(effective,shell,args,plan)
            self.assertEqual(effective["K2RT46_HC_SHARED"],"1")
            with self.assertRaises(ValueError):
                validate(effective,shell,args,plan)
            wrong=copy.deepcopy(plan)
            wrong["graph_flags"]["K2RT46_QSA_DIRECT_WIDE"]="1"
            with self.assertRaises(ValueError):
                validate(env(),shell,args,wrong)
            (d/"provider.so").write_bytes(b"other build")
            with self.assertRaises(ValueError):
                validate(env(),shell,args,plan)


if __name__=="__main__":
    unittest.main()
