# SPDX-License-Identifier: Apache-2.0
"""Real runtime inventory. No ELF load, benchmark or operator submission."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from compiler import kl1_operators as routes
from compiler.kl1_attention import Flash, Tensor
from compiler.kl1_dense import Projection, Measurement, compile_projection
from compiler.registry import Catalog, manifest
from compiler.portfolio import Limits, Op, View, digest
from runtime.kl1.operators import inventory


def flash(m=129,s=512,d=64,h=32,hk=4):
    q = Tensor(4,(d,m,h),(4,d*h*4,d*4))
    k = Tensor(2,(d,s,hk),(2,d*hk*2,d*2))
    mask = Tensor(2,(s,m,1),(2,s*2,s*m*2))
    y = Tensor(4,(d,h,m),(4,4*d,4*d*h))
    return Flash(q,k,k,mask,y,0x3db504f3,"row-kq",digest("mask"))


class Operators(TestCase):
    def setUp(self):
        self.rows = {r["impl_id"]:r for r in inventory()}

    def nominate(self,key,shape,*,hardware="host-only",profile="standard",contract=None):
        row = self.rows[key]
        if isinstance(shape,tuple):
            request = Op(row["op"],shape,row["dtype"],digest((row["op"],shape)))
            contract = contract or row["contract"]
        else:
            request = shape
            contract = contract or (shape.arithmetic if type(shape) is Projection else shape.contract)
        limits = Limits(hardware,frozenset(["pd0"]),frozenset([contract]),(1<<30,0))
        opts = {} if type(request) is not Op else dict(source=View("input","caller"),target=View("output","caller"))
        return routes.nominate(request,limits,impl_id=key,profile=profile,**opts)

    def test_general_vision_llm_provenance(self):
        p = Projection(2048,6144,17,digest("W"),digest("X"),digest("Y"),"v7-dual-a8")
        cases = (("kl1.tensor.linear",(128,4096,256)),("kl1.pool.fc_i8",(128,4096,256)),
                 ("kl1.vision.resnet50",(1,3,224,224)),("kl1.vision.conv3x3",(1,32,320,64,64)),
                 ("kl1.dense.q4",p),("kl1.dense.q4.long",p),
                 ("kl1.flash.row58.short",flash()),("kl1.flash.row58.long",flash(s=1024)))
        for key,request in cases:
            with self.subTest(key=key):
                row = self.rows[key]
                result = self.nominate(key,request)
                self.assertEqual(result["inventory_digest"],digest(row))
                self.assertEqual(result["impl_id"],key)
                self.assertEqual(result["artifact_digest"],row["artifact_sha256"])
                self.assertEqual(result["proof"],row["proof_sha256"])
                self.assertIsNone(result["price_ns"])
                self.assertFalse(result["deploy"])
                self.assertNotEqual(result["dispatch_key"],self.nominate(key,request,hardware="other")["dispatch_key"])

    def test_approved_resnet_board_binding(self):
        row = self.rows["kl1.vision.resnet50"]
        request = Op("resnet50",(1,3,224,224),"f32",digest("board command and ordered inputs"))
        source, target = View("f32-nchw","host"), View("f32-logits","host")
        modules = {name:digest(name) for name in (
            "libk2rt_resnet50.so", "libk2rt_native_arena.so", "libk2rt.so",
            "libxpurt.so.1", "libxpuapi.so")}
        limits = Limits("board-fixture",frozenset(("pd0","pd1",*modules.values())),
                        frozenset((row["contract"],)),(1<<28,1<<28))
        args = dict(profile="board-check",impl_id=row["impl_id"],source=source,target=target,
                    installed=modules)
        approval = dict(impl_id=row["impl_id"],abi="vision_run",entry="vision_run",
                        targets=[0,1],components=modules,proof=digest("separate device witness"),
                        request=digest([request,limits,args["profile"],source,target]))

        def pick(document=approval, sha=None, op=request, bound=limits, **changes):
            return routes.nominate(op,bound,approval=document,approved_sha256=sha or digest(document),
                                   **(args | changes))

        ticket = pick()
        self.assertEqual(ticket["impl_id"], row["impl_id"])
        self.assertEqual(ticket["artifact_digest"], modules[row["artifact"]])
        self.assertEqual(dict(ticket["dependencies"]),
                         {name:sha for name,sha in modules.items() if name!=row["artifact"]})
        self.assertEqual(ticket["approval_sha256"], digest(approval))
        self.assertEqual(ticket["targets"], (0,1))
        self.assertEqual(ticket["proof"], approval["proof"])
        self.assertIsNone(ticket["price_ns"])
        self.assertFalse(ticket["deploy"])

        legacy = dict(row["dependencies"]) | {row["artifact"]:row["artifact_sha256"]}
        historical = routes.nominate(request,limits,**(args | {"installed":legacy}))
        self.assertEqual(historical["proof"],row["proof_sha256"])
        with self.assertRaises(ValueError):
            routes.nominate(request,limits,**args)
        for changes in (
            dict(sha=digest("wrong pin")),
            dict(op=replace(request,semantic_sha256=digest("other command"))),
            dict(op=replace(request,shape=(2,3,224,224))),
            dict(bound=replace(limits,budget=(1<<28,0))),
            dict(bound=replace(limits,capabilities=limits.capabilities-{"pd1"})),
            dict(installed={**modules,"libk2rt_native_arena.so":digest("different arena")}),
            dict(installed={**modules,"unexpected":digest("extra")}),
            dict(installed=legacy),
            dict(document=approval | {"proof":row["proof_sha256"]}),
            dict(document=approval | {"targets":[1,0]}),
            dict(document=approval | {"targets":[False,True]}),
            dict(document=approval | {"abi":"vision_open"}),
            dict(revision="guarded"),
            dict(impl_id="kl1.vision.conv3x3"),
        ):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                pick(**changes)
        for kw in (dict(approval=approval), dict(approved_sha256=digest(approval))):
            with self.assertRaises(ValueError):
                routes.nominate(request,limits,**args,**kw)

    def test_approved_resnet_in_exact_controller_assembly(self):
        root = Path(__file__).resolve().parents[1]
        tool = runpy.run_path(str(root/"tools/kl1/controller.py"))
        with TemporaryDirectory() as directory:
            stage = Path(directory)/"controller"
            source = "a"*40
            manifest = tool["manifest"](root,source)
            pin = sha256(manifest).hexdigest()
            tool["assemble"](root,stage,source=source,expected=pin)
            self.assertEqual(tool["verify"](stage,expected=pin),(source,40,pin))
            subprocess.run([sys.executable,"-ISB","-c",'''
import sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0,str(root))
assert not (root/"runtime/kl1/evidence").exists()
from compiler.kl1_operators import nominate
from compiler.portfolio import Limits, Op, View, digest
components = {name:digest(name) for name in (
    "libk2rt_resnet50.so","libk2rt_native_arena.so","libk2rt.so","libxpurt.so.1","libxpuapi.so")}
profile = "isolated-controller"
impl = "kl1.vision.resnet50"
source,target = View("f32-nchw","host"),View("f32-logits","host")
limits = Limits("board-fixture",frozenset(("pd0","pd1",*components.values())),
                frozenset(("fp32-nchw-xdnn-int16-separate-residual",)),(1<<28,1<<28))
request = Op("resnet50",(1,3,224,224),"f32",digest("board command and ordered inputs"))
approval = dict(impl_id=impl,abi="vision_run",entry="vision_run",targets=[0,1],
                components=components,proof=digest("independent fixture"),
                request=digest([request,limits,profile,source,target]))
def select(document, pin):
    return nominate(request,limits,profile=profile,impl_id=impl,source=source,target=target,
                    installed=components,approval=document,approved_sha256=pin)
pin = digest(approval)
ticket = select(approval,pin)
assert (ticket["impl_id"],ticket["approval_sha256"],ticket["targets"]) == (impl,pin,(0,1))
assert ticket["artifact_digest"] == components["libk2rt_resnet50.so"]
assert ticket["price_ns"] is None and not ticket["deploy"]
for document, invalid in ((approval,digest("wrong approval")), (dict(approval,targets=[0]),None)):
    try:
        select(document,invalid or digest(document))
    except ValueError:
        pass
    else:
        raise AssertionError("unapproved board selection")
for name,module in sys.modules.items():
    if name.split(".")[0] in {"compiler","runtime","frameworks"} and getattr(module,"__file__",None):
        assert Path(module.__file__).resolve().is_relative_to(root)
'''],cwd=stage,check=True)

    def test_approved_logical_card(self):
        impl = "kl1.logical.card"
        contract = "logical-card-fc-i8-split-n"
        request = Op("linear",(64,128,384),"i8,i8->f32",digest("command and input fixture"))
        source,target = View("i8-row-major","host"),View("f32-row-major","host")
        argv = ("/fixture/k2rt-card-bench","single","64","384","128","split_n","1")
        components = {name:digest(name) for name in (
            "k2rt-card-bench","k2rt-card-worker","libk2rt_card.so",
            "libk2rt.so","libxpurt.so.1","libxpuapi.so")}
        profile = "approved-board"
        limits = Limits("board-fixture",frozenset(("pd0","pd1",*components.values())),
                        frozenset((contract,)),(1<<28,1<<28))
        doc = dict(impl_id=impl,abi="k2rt_card_get_api",entry="run",targets=[0,1],
                   components=components,proof=digest("reviewed board receipt"),argv=list(argv),
                   request=digest([request,limits,profile,source,target]))
        args = dict(profile=profile,impl_id=impl,source=source,target=target,installed=components,argv=argv)

        def pick(document=doc, op=request, bound=limits, **changes):
            return routes.nominate(op,bound,approval=document,approved_sha256=digest(document),**(args | changes))

        ticket = pick()
        self.assertEqual((ticket["artifact_digest"],ticket["abi"],ticket["entry"],ticket["argv"]),
                         (components["libk2rt_card.so"],"k2rt_card_get_api","run",argv))
        self.assertEqual(ticket["targets"],(0,1))
        self.assertIsNone(ticket["price_ns"])
        self.assertFalse(ticket["deploy"])
        for invalid in (
            dict(document=doc | {"targets":[1,0]}),
            dict(document=doc | {"entry":"fc_i8"}),
            dict(document=doc | {"price_ns":1}),
            dict(installed=components | {"k2rt-card-worker":digest("other worker")}),
            dict(bound=replace(limits,capabilities=limits.capabilities-{"pd1"})),
            dict(op=replace(request,shape=(64,384,128))),
            dict(argv=(*argv[:5],"auto","1")),
            dict(argv=("/other/k2rt-card-bench",*argv[1:])),
            dict(revision="guarded"),
            dict(impl_id="kl1.pool.fc_i8"),
        ):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                pick(**invalid)
        with self.assertRaises(ValueError):
            routes.nominate(request,limits,**args)

        def reseal(shape):
            m,k,n = shape
            op = replace(request,shape=shape)
            command = (argv[0],"single",str(m),str(n),str(k),"split_n","1")
            approval = doc | {"request":digest([op,limits,profile,source,target]),"argv":list(command)}
            return pick(document=approval,op=op,argv=command)

        for shape in ((33,128,256),(32,128,255),(32,127,256),(32,128,128),
                      (4128,128,256),(32,4224,256),(32,128,8320)):
            with self.subTest(shape=shape),self.assertRaisesRegex(ValueError,"split_n dimensions"):
                reseal(shape)
        words = (32,128,256)
        self.assertEqual(reseal(words)["argv"][2:5],("32","256","128"))
        self.assertEqual(words[0]*words[2],8192)

    def test_declines(self):
        for key,request in (("kl1.tensor.linear",(65536,32768,128)),
                            ("kl1.vision.resnet50",(2,3,224,224)),
                            ("kl1.vision.conv3x3",(1,65,320,64,64)),
                            ("kl1.flash.row58.short",flash(s=768)),
                            ("kl1.flash.row58.long",flash(m=130)),
                            ("kl1.dense.q4",flash())):
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.nominate(key,request)
        with self.assertRaises(ValueError):
            self.nominate("kl1.flash.row58.short",flash(),contract="row-online")

    def test_short_long_disambiguation(self):
        limits = Limits("fixture",frozenset(["pd0"]),frozenset(["row-kq"]),(1<<29,0))
        def pick(request,**options):
            return routes.nominate(request,limits,profile="one",**options)
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            pick(flash())
        self.assertEqual(pick(flash(s=768))["impl_id"],"kl1.flash.row58.long")
        for key in ("kl1.flash.row58.short","kl1.flash.row58.long"):
            row = self.rows[key]
            pins = dict(row["dependencies"])
            pins[row["artifact"]] = row["artifact_sha256"]
            self.assertEqual(pick(flash(),installed=pins)["impl_id"],key)
            for name in pins:
                with self.assertRaises(ValueError):
                    pick(flash(),impl_id=key,installed=pins|{name:digest("stale")})
            with self.assertRaises(ValueError):
                pick(flash(s=1024),impl_id="kl1.flash.row58.short",installed=pins)

    def test_dense_calibration_does_not_derive_from_inventory(self):
        row = self.rows["kl1.dense.q4"]
        pins = dict(row["dependencies"])
        pins[row["artifact"]] = row["artifact_sha256"]
        p = Projection(2048,6144,17,digest("W"),digest("X"),digest("Y"),"v7-dual-a8")
        limits = Limits(digest("fixture"),frozenset(("pd0",*pins.values())),frozenset([p.arithmetic]),(1<<30,0))
        static = routes.nominate(p,limits,profile="one",installed=pins)
        self.assertTrue(static["installed_match"])
        self.assertIsNone(static["price_ns"])
        # Pure host fixture exercising an independent approval path. The
        # historical link record is never submitted as a timing observation.
        measurement = Measurement(p,limits.hardware,static["artifact_digest"],0,"fixture",p.oracle,
                                   (digest("test-only"),),(13,14),0,1<<25,2,True,True)
        provider = routes.describe_provider(p,measurement.offer(),limits,profile="one",
                                            installed=pins,evidence_level="operator")
        with self.assertRaisesRegex(ValueError,"different request"):
            routes.describe_provider(replace(p,weight=digest("different")),measurement.offer(),limits,
                                     profile="one",installed=pins,evidence_level="operator")
        for invalid in (replace(provider,impl_id="kl1.dense.q4.long"),
                        replace(provider,inventory_digest=digest("drift")),
                        replace(provider,evidence_level="model"),
                        replace(provider,native_request=p.operation()),
                        replace(provider,native_request=replace(p,activation=digest("drift"))),
                        replace(provider,offer=replace(provider.offer,proof=static["proof"]))):
            with self.assertRaises(ValueError):
                manifest((invalid,),limits,"one")
        with self.assertRaisesRegex(ValueError,"dependencies"):
            manifest((provider,),replace(limits,capabilities=frozenset(["pd0",static["artifact_digest"]])),"one")
        approved = digest(manifest((provider,),limits,"one"))
        catalog = Catalog((provider,),limits,"one",approved)
        plan = compile_projection(p,0,[measurement],limits,lambda x:x.recipe,catalog=catalog)
        selected, = plan.record()["providers"]
        self.assertEqual(plan.invoke(),("fixture",))
        for field in ("inventory_digest","impl_id","dispatch_key","artifact_digest","numeric_contract"):
            self.assertEqual(selected[field],static[field])

    def test_complete_inventory_and_dtype(self):
        for key,row in self.rows.items():
            with self.subTest(key=key):
                if row["dtype"] is None:
                    self.assertEqual(row["op"],"attention")
                    self.nominate(key,flash())
                    raw = Op("attention",(64,32,4,129,512),flash().operation().dtype,digest("bypass"))
                    with self.assertRaises(ValueError):
                        self.nominate(key,raw,contract=row["contract"])
                    continue
                # Exercise actual ordered axes and whitelist wildcards, including
                # physical padded extents of the W8 gated and linear implementations.
                constraint = row["constraints"]
                lower = tuple(lo for lo,_,_ in constraint["bounds"])
                pattern = (constraint["allowed"] or (lower,))[0]
                shape = tuple(x or lo for x,lo in zip(pattern,lower,strict=True))
                if row["entry"] in ("run_device","run_io"):
                    # Plain Op cannot establish ownership or per-layer scope.
                    with self.assertRaises(ValueError):
                        self.nominate(key,shape)
                else:
                    self.assertEqual(self.nominate(key,shape)["impl_id"],key)
                invalid = Op(row["op"],shape,"wrong",digest("dtype"))
                with self.assertRaises(ValueError):
                    self.nominate(key,invalid,contract=row["contract"])

    def test_revision_requires_explicit_artifact_and_dependencies(self):
        key = "kl1.flash.row58.long"
        old = next(row for row in inventory(revision="18c6eb3") if row["impl_id"]==key)
        current = self.rows[key]
        self.assertNotEqual(old["artifact_sha256"],current["artifact_sha256"])
        files = dict(old["dependencies"])
        files[old["artifact"]] = old["artifact_sha256"]
        limits = Limits("fixture",frozenset(["pd0"]),frozenset(["row-kq"]),(1<<29,0))
        def pick(**options):
            return routes.nominate(flash(s=1024),limits,profile="audit",installed=files,**options)
        self.assertEqual(pick(revision="18c6eb3")["inventory_digest"],digest(old))
        with self.assertRaises(ValueError):
            pick()
        with self.assertRaises(ValueError):
            pick(revision="unknown")
