"""Host tests only. No SDK, Linux devices or privileged paths."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import reserve as r

M = 1 << 20
PAIR = {0: 4*M, 1: 4*M}
ARCHIVE = Path(os.environ.get("K2RT_TEST_ARCHIVE",
               Path(__file__).resolve().parents[3] / "evidence/device/pool-01/paired"))


def contend(path, index, barrier, responses):
    ledger = r.Ledger(path)
    barrier.wait(timeout=45)
    try:
        ledger.reserve("race-%s" % index, PAIR)
        decision = "held"
    except r.Denied:
        decision = "denied"
    responses.put((index, os.getpid(), decision))


def race(path):
    ctx = mp.get_context("spawn")
    barrier, responses = ctx.Barrier(8), ctx.Queue()
    children = [ctx.Process(target=contend, args=(path, i, barrier, responses)) for i in range(8)]
    for child in children:
        child.start()
    try:
        rows = sorted(responses.get(timeout=60) for _ in children)
    finally:
        for child in children:
            child.join(60)
            if child.exitcode != 0:
                raise RuntimeError("host contender exit %r" % child.exitcode)
    return rows


def crash(path):
    r.Ledger(path).reserve("orphan", PAIR)
    os._exit(73)


def compete_launch(path, key, barrier, events, release):
    ledger = r.Ledger(path)
    def spawn(argv, **kw):
        if argv[-1] == "0":
            events.put(("before_first_spawn", os.getpid(), ledger.status()["total"]))
            if not release.wait(45):
                raise TimeoutError("launch barrier")
        return subprocess.Popen([sys.executable, "-B", "-S", str(Path(__file__).resolve()),
                                 "worker", argv[-1], str(ARCHIVE), "ok"], **kw)
    with patch.object(r, "_preflight"), patch.object(r, "_spawn", side_effect=spawn):
        barrier.wait(45)
        try:
            receipt = r.run(ledger, key, "k2rt-pool")
        except r.Denied:
            events.put(("denied", os.getpid(), ledger.status()["total"]))
            return
        events.put(("complete", os.getpid(), receipt["child_pids"]))


def launch_race(path):
    ctx = mp.get_context("spawn")
    barrier, events, release = ctx.Barrier(3), ctx.Queue(), ctx.Event()
    children = [ctx.Process(target=compete_launch, args=(path, "launch-%d" % i,
                barrier, events, release)) for i in range(3)]
    for child in children:
        child.start()
    try:
        rows = sorted(events.get(timeout=60) for _ in children)
    finally:
        release.set()
        for child in children:
            child.join(60)
            if child.exitcode != 0:
                raise RuntimeError("launcher exit %r" % child.exitcode)
    rows.append(events.get(timeout=5))
    return rows


class Tests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.base = Path(self.scratch.name)
        self.db = r.Ledger(self.base / "quota.db")

    def test_ggml_reserves_full_cap_and_requires_retirement(self):
        from frameworks.ggml.model.frontend import Geometry, Invocation

        page = 131072
        cap = 32768
        total = page * cap
        plan = ["plain",256,256,17,17,"last",2,2048,256,[1,2,4096,0,0,0,0],[1,3,92,0,0,0,0]]
        args = ("plain", "model", "ids", *map(str, plan[1:9]))
        calls = ((0,17,16,1), *((17+i,1,0,i+2) for i in range(6)))
        invocation = Invocation("plain", args, json.dumps(plan,separators=(",",":")), calls,
                                "e"*64, "d"*64, 256, "ggml-scheduled-q6_k",
                                Geometry(3, False, 14, 14, False, False))
        args, env = invocation.command("scores")
        argv = (str(self.base / "k2rt-ggml"), *args[1:])
        env.update(KUNLUN_PP_W4="0", KUNLUN_PP_W8="0")
        libraries = {name: "a"*64 for name in (
            "libllama.so.0", "libggml.so.0", "libggml-base.so.0", "libggml-cpu.so.0",
            "libggml-kunlun.so.0", "libkunlunk200.so.0", "libxpurt.so.1", "libxpuapi.so")}
        identity = {key: "b"*64 for key in ("controller","package","recheck","parent","image","program")}
        installed = dict(identity, dependencies=libraries, model=invocation.model_sha256,
                         input=invocation.input_sha256)

        def bind(request, limit=cap, *, approved_argv=argv, approved_env=env, mode="check",
                 variant="original", **extra):
            envelope = dict(identity, request=request, boot="test", card=self.db.bdf, pd=0,
                            page_bytes=page, limit_pages=limit, margin_pages=3072, seconds=30, issues=1,
                            tag="test", mode=mode, variant=variant, dependencies=libraries,
                            argv=list(approved_argv), env=approved_env,
                            launcher=dict(PATH="/bin", HOME="/test", LANG="C", LD_LIBRARY_PATH="/test/lib"))
            raw = json.dumps(envelope,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
            return dict(dict(bdf=self.db.bdf, command_sha256=r.sha(raw), argv=approved_argv,
                        env=approved_env, invocation=invocation, binding=envelope, installed=installed,
                        page_bytes=page, limit_pages=limit, margin_pages=3072), **extra)

        old = r.Ledger(self.base / "old.db")
        old.initialize(2 << 30, {0: 2 << 30, 1: 2 << 30})
        with patch.object(old, "_finish") as finish, patch.object(r, "_spawn") as spawn:
            for old_cap in (32768, 20480):
                with self.assertRaisesRegex(r.Denied, "card quota"):
                    r.run_ggml(old, "old", **bind("old", old_cap),
                               inspect_free=lambda: self.fail("unexpected free-page check"),
                               run_checked=lambda *_: self.fail("unexpected launch"))
            finish.assert_not_called()
            spawn.assert_not_called()

        self.db.initialize(2*total, {0: total, 1: total})
        unsigned = bind("bad")
        for key in ("invocation", "binding", "installed"):
            unsigned.pop(key)
        with self.assertRaises(TypeError):
            r.run_ggml(self.db, "bad", **unsigned, inspect_free=lambda: self.fail("unexpected preflight"),
                       run_checked=lambda *_: self.fail("unexpected launch"))
        for changed, message in (
            (bind("bad", command_sha256="f"*64), "approval mismatch"),
            (bind("bad", installed=dict(installed, program="f"*64)), "binding rejected"),
            (bind("bad", installed=dict(installed, dependencies={})), "binding rejected"),
            (bind("bad", approved_argv=(*argv[:2], "other-model", *argv[3:])), "binding rejected"),
            (bind("bad", approved_env=dict(env, LD_PRELOAD="/other")), "binding rejected"),
            (bind("bad", approved_argv=(*argv, "4"), mode="time"), "binding rejected"),
            (bind("bad", argv=(*argv[:-1], "999")), "runtime command differs"),
            (bind("bad", env=dict(env, KUNLUN_PP_W8="1")), "runtime command differs"),
            (bind("bad", limit_pages=cap-1), "runtime command differs"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                r.run_ggml(self.db, "bad", **changed,
                           inspect_free=lambda: self.fail("unexpected free-page check"),
                           run_checked=lambda *_: self.fail("unexpected launch"))
        self.assertEqual(self.db.status()["total"], 0)

        with self.assertRaisesRegex(ValueError, "insufficient free"):
            r.run_ggml(self.db, "no-pages", **bind("no-pages"), inspect_free=lambda: cap+3071,
                       run_checked=lambda *_: self.fail("unexpected launch"))
        self.assertEqual(self.db.status()["total"], 0)

        def launch(command, actual_argv, actual_env):
            self.assertEqual((actual_argv, actual_env), (argv, env))
            self.assertEqual(self.db.status()["held"], {0: total, 1: total})
            with self.assertRaises(r.Denied):
                self.db.reserve("rival", {1: page})
            return dict(request=command["request"], command_sha256=command["command_sha256"],
                        rc=0, closed=True, idle=True, receipt_sha256="b"*64)

        record = r.run_ggml(self.db, "success", **bind("success"), inspect_free=lambda: cap+3072,
                            run_checked=launch)
        self.assertEqual(record["charges"][0], total)
        self.assertEqual(record["command"]["limit_pages"], cap)
        self.assertEqual(self.db.status()["total"], 0)

        for mode,variant,approved_argv,approved_env in (
            ("time","original",(*argv,"3"),env.copy()),
            ("check","adaptive",argv,dict(env,KUNLUN_M1_FA_1024="1",KUNLUN_HPC54_AUTO="1",
                                          GGML_KUNLUN_SINGLE_RMS_MUL_QUEUE="1")),
        ):
            with self.subTest(mode=mode,variant=variant):
                request = variant+"-"+mode
                caller_env = approved_env.copy()
                command = bind(request,approved_argv=approved_argv,approved_env=caller_env,mode=mode,variant=variant)

                def mutate_after_binding():
                    caller_env["KUNLUN_PP_W8"] = "1"
                    command["binding"]["argv"][4] = "other-output"
                    return cap+3072

                def verify_snapshot(record, actual_argv, actual_env):
                    self.assertEqual((actual_argv,actual_env),(approved_argv,approved_env))
                    self.assertNotIn("catalog",record)
                    return launch(record,argv,env)

                r.run_ggml(self.db,request,**command,inspect_free=mutate_after_binding,run_checked=verify_snapshot)

        def mismatched(command, actual_argv, actual_env):
            return dict(launch(command, actual_argv, actual_env), command_sha256="c"*64)

        with self.assertRaisesRegex(ValueError, "unconfirmed model retirement"):
            r.run_ggml(self.db, "unproved", **bind("unproved"), inspect_free=lambda: cap+3072,
                       run_checked=mismatched)
        self.assertEqual(self.db.status()["total"], 2*total)

    def test_ggml_catalog_is_bound_before_reservation_and_to_retirement(self):
        from copy import deepcopy
        from dataclasses import replace
        from compiler.portfolio import Limits, Offer, Op, View, digest
        from compiler.registry import Catalog, Provider, manifest
        from frameworks.ggml.model.frontend import Geometry, Invocation

        page, pages, prefix = 131072, 256, 128
        budget = page * pages
        model, inputs, program = "a"*64, "b"*64, "c"*64
        plan = ["plain",1024,prefix,prefix,prefix,"last",2,2048,256,
                [1,2,4096,0,0,0,0],[1,3,4*(prefix+6),0,0,0,0]]
        job = Invocation("plain", ("plain","model","ids",*map(str,plan[1:9])),
                         json.dumps(plan,separators=(",",":")),
                         ((0,prefix,prefix-1,1),*((prefix+i,1,0,i+2) for i in range(6))),
                         model, inputs, 256, "ggml-scheduled-q6_k",
                         Geometry(3,False,14,14,False,False))
        arg, env = job.command("scores",repeats=3)
        argv = (str(self.base/"k2rt-ggml"),*arg[1:])
        env.update(KUNLUN_PP_W4="0",KUNLUN_PP_W8="0",KUNLUN_M1_FA_1024="1",
                   KUNLUN_HPC54_AUTO="1",GGML_KUNLUN_SINGLE_RMS_MUL_QUEUE="1")
        dependencies = {name: f"{i:064x}" for i,name in enumerate((
            "libllama.so.0","libggml.so.0","libggml-base.so.0","libggml-cpu.so.0",
            "libggml-kunlun.so.0","libkunlunk200.so.0","libxpurt.so.1","libxpuapi.so"),1)}
        identities = dict(controller="d"*64,package="e"*64,recheck="f"*64,
                          parent="1"*64,image="2"*64,program=program,dependencies=dependencies)
        installed = dict(identities,model=model,input=inputs)
        historical_requires = frozenset(dependencies.values()) | {program,"pd0"}
        image = identities["image"]
        requires = historical_requires | {image,digest([image,dependencies])}
        contract = "ggml-plain-dense-teacher6-last-reset-inclusive"
        limits = Limits("kl1-pd0",requires,frozenset((contract,)),(budget,))
        op = Op("ggml-teacher6-model",(2,2048,prefix,256),"i32->f32",
                digest([[model,inputs],prefix,1024,prefix,6,"last"]))
        offer = Offer("ggml-adaptive",(op,),View("i32-ids","host"),View("f32-scores","host"),
                      limits.hardware,requires,contract,(budget,),(123456,),"3"*64)
        def make_catalog(item=offer, bounds=limits):
            providers = (Provider(None,item,None,item.recipe,program,"model"),)
            profile = "measured-controller"
            return Catalog(providers,bounds,profile,digest(manifest(providers,bounds,profile)))

        catalog = make_catalog()
        historical_offer = replace(offer,requires=historical_requires)
        historical_catalog = make_catalog(historical_offer,replace(limits,capabilities=historical_requires))
        commitment = dict(provider=catalog.binding(offer),price_ns=offer.ns)
        binding = dict(identities,request="model",boot="test",card=self.db.bdf,pd=0,page_bytes=page,
                       limit_pages=pages,margin_pages=1,seconds=30,issues=1,tag="test",mode="time",
                       variant="adaptive",argv=list(argv),env=env,
                       launcher=dict(PATH="/bin",HOME="/test",LANG="C",LD_LIBRARY_PATH="/test/lib"),
                       catalog=commitment)

        def run(document=binding, approved_catalog=catalog, **changes):
            canonical = json.dumps(document,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
            args = dict(bdf=self.db.bdf,command_sha256=r.sha(canonical),argv=argv,env=env,
                        invocation=job,binding=document,installed=installed,page_bytes=page,
                        limit_pages=pages,margin_pages=1,inspect_free=lambda: pages+1,
                        run_checked=launch,catalog=approved_catalog)
            return r.run_ggml(self.db,"model",**(args|changes))

        def launch(command, actual_argv, actual_env):
            self.assertEqual(command["catalog"],commitment)
            self.assertEqual((actual_argv,actual_env),(argv,env))
            command["catalog"]["price_ns"] = 1
            return dict(request=command["request"],command_sha256=command["command_sha256"],
                        rc=0,closed=True,idle=True,receipt_sha256="4"*64)

        self.db.initialize(budget,{0:budget})
        no_catalog = dict(binding)
        no_catalog.pop("catalog")
        changed_proof = deepcopy(binding)
        changed_proof["catalog"]["provider"]["proof"] = "5"*64
        changed_recipe = dict(binding,variant="original",env={
            k:env[k] for k in ("K2RT_GGML_REQUEST","KUNLUN_PP_W4","KUNLUN_PP_W8")})
        changed_mode = dict(binding,mode="check",argv=list(argv[:-1]))
        changed_program = dict(binding,program="6"*64)
        changed_libraries = dict(binding,dependencies=dict(dependencies,**{"libggml-cpu.so.0":"7"*64}))
        changed_image = dict(binding,image="a1"*32)
        swapped = dict(dependencies)
        base,cpu = "libggml-base.so.0","libggml-cpu.so.0"
        swapped[base],swapped[cpu] = swapped[cpu],swapped[base]
        self.assertEqual(set(swapped.values()),set(dependencies.values()))
        swapped_names = dict(binding,dependencies=swapped)
        historical_binding = dict(binding,catalog=dict(
            provider=historical_catalog.binding(historical_offer),price_ns=historical_offer.ns))
        rejected = [
            (historical_binding,historical_catalog,{}),
            (binding,None,{}),
            (no_catalog,catalog,{}),
            (no_catalog,None,{}),
            (no_catalog,None,{"command_sha256":r.sha(json.dumps(
                binding,sort_keys=True,separators=(",",":")).encode())}),
            (changed_proof,catalog,{}),
            (dict(binding,catalog=dict(commitment,price_ns=offer.ns+1)),catalog,{}),
            (binding,make_catalog(replace(offer,proof="8"*64)),{}),
            (binding,make_catalog(replace(offer,samples_ns=(offer.ns+1,))),{}),
            (dict(binding,request="other"),catalog,{}),
            (dict(binding,pd=1),catalog,{}),
            (dict(binding,card="0000:02:00.0"),catalog,{}),
            (dict(binding,limit_pages=pages+1),catalog,{"limit_pages":pages+1}),
            (changed_recipe,catalog,{"env":changed_recipe["env"]}),
            (changed_mode,catalog,{"argv":argv[:-1]}),
            (changed_program,catalog,{"installed":dict(installed,program=changed_program["program"])}),
            (changed_libraries,catalog,{"installed":dict(installed,dependencies=changed_libraries["dependencies"])}),
            (changed_image,catalog,{"installed":dict(installed,image=changed_image["image"])}),
            (swapped_names,catalog,{"installed":dict(installed,dependencies=swapped)}),
            (binding,catalog,{"invocation":replace(job,model_sha256="9"*64),
                              "installed":dict(installed,model="9"*64)}),
            (binding,catalog,{"invocation":replace(job,input_sha256="a"*64),
                              "installed":dict(installed,input="a"*64)}),
        ]
        for changed_plan, changed_calls in (
            ([*plan[:1],256,*plan[2:]],job.calls),
            ([*plan[:2],512,512,512,*plan[5:10],[1,3,2072,0,0,0,0]],
             ((0,512,511,1),*((512+i,1,0,i+2) for i in range(6)))),
        ):
            changed_job = replace(job,wire=json.dumps(changed_plan,separators=(",",":")),calls=changed_calls,
                                  args=(*job.args[:3],*map(str,changed_plan[1:9])))
            changed_args, frontend_env = changed_job.command("scores",repeats=3)
            changed_argv = (argv[0],*changed_args[1:])
            changed_env = dict(env,**frontend_env)
            rejected.append((dict(binding,argv=list(changed_argv),env=changed_env),catalog,
                             dict(argv=changed_argv,env=changed_env,invocation=changed_job)))
        with patch.object(self.db,"_reserve",side_effect=AssertionError("unexpected booking")):
            for document, approval, changes in rejected:
                with self.subTest(document=document, changes=changes.keys()), self.assertRaises(ValueError):
                    run(document,approval,**changes)
        result = run()
        self.assertEqual(result["command"]["catalog"],commitment)
        with self.db._transaction() as book:
            stored, = book.execute("SELECT proof FROM jobs WHERE request='model'").fetchone()
        self.assertEqual(json.loads(stored)["command"]["catalog"],commitment)

    def test_atomic_partial_pd(self):
        self.db.initialize(20*M, {0: 8*M, 1: 4*M, 2: 8*M})
        self.db.reserve("single", {1: M})
        with self.assertRaisesRegex(r.Denied, "PD 1"):
            self.db.reserve("pair", PAIR)
        self.assertEqual(self.db.status()["held"], {0: 0, 1: M, 2: 0})
        self.db.reserve("multiple", {0: 8*M, 1: 3*M, 2: 8*M})
        self.assertEqual(self.db.status()["total"], 20*M)

    def test_card_and_types(self):
        self.db.initialize(8*M, {0: 8*M, 1: 8*M})
        for request in ({}, {0: True}, {True: 1}, {1: 0}, {2: 64}, {0: 2**63}, {"0": M}):
            with self.assertRaises(ValueError):
                self.db.reserve("bad", request)
        self.db.reserve("first", {1: 64})
        with self.assertRaisesRegex(r.Denied, "card"):
            self.db.reserve("second", PAIR)
        self.assertEqual(self.db.status()["total"], 64)
        with self.assertRaises(FileExistsError):
            self.db.initialize(16*M, {0: 8*M, 1: 8*M})

    def test_missing_db_not_recreated(self):
        with self.assertRaises(Exception):
            self.db.reserve("missing", PAIR)
        self.assertFalse(self.db.path.exists())

    def test_bdf_isolation(self):
        self.db.initialize(8*M, PAIR)
        self.db.reserve("same", PAIR)
        other = r.Ledger(self.base/"other.db", bdf="0000:02:00.0")
        other.initialize(8*M, PAIR)
        with patch.object(r, "_preflight"), patch.object(r, "_spawn") as spawn:
            with self.assertRaisesRegex(ValueError, "BDF"):
                r.run(other, "wrong", "k2rt-pool")
            spawn.assert_not_called()
        self.assertEqual(other.status()["total"], 0)
        other.reserve("same", {1: 4*M})
        self.assertEqual(other.status()["held"], {0: 0, 1: 4*M})
        self.assertEqual(self.db.status()["held"], PAIR)
        with self.assertRaises(ValueError):
            r.Ledger(self.db.path, bdf=other.bdf).status()
        for bdf in ("00:01.0", "0000:01:20.0", "0000:01:00.8", "0000:0A:00.0", None):
            with self.assertRaises(ValueError):
                r.Ledger(self.db.path, bdf=bdf)

    def test_failure_boundary(self):
        self.db.initialize(8*M, PAIR)
        with patch.object(r, "_preflight"), patch.object(r, "_spawn") as spawn:
            with patch.object(Path, "mkdir", side_effect=PermissionError("output denied")):
                with self.assertRaises(PermissionError):
                    r.run(self.db, "before", "k2rt-pool")
            spawn.assert_not_called()
            self.assertEqual(self.db.status()["total"], 0)
            with self.assertRaises(r.Denied):
                self.db.reserve("before", PAIR)
            spawn.side_effect = OSError("spawn attempted")
            with self.assertRaises(OSError):
                r.run(self.db, "attempt", "k2rt-pool")
            spawn.assert_called_once()
            self.assertEqual(self.db.status()["held"], PAIR)

    def test_crash_and_retry(self):
        self.db.initialize(8*M, PAIR)
        proc = mp.get_context("spawn").Process(target=crash, args=(self.db.path,))
        proc.start()
        proc.join(30)
        self.assertEqual(proc.exitcode, 73)
        self.assertEqual(self.db.status()["held"], PAIR)
        with self.assertRaises(r.Denied):
            self.db.reserve("orphan", PAIR)
        with self.assertRaises(r.Denied):
            self.db.reserve("new", PAIR)

    def test_contenders(self):
        self.db.initialize(16*M, {0: 8*M, 1: 8*M})
        rows = race(self.db.path)
        self.assertEqual(sum(out == "held" for _, _, out in rows), 2)
        self.assertEqual(self.db.status()["total"], 16*M)

    def test_launch_race(self):
        self.db.initialize(8*M, PAIR)
        rows = launch_race(self.db.path)
        self.assertEqual([event for event, _, _ in rows],
                         ["before_first_spawn", "denied", "denied", "complete"])
        self.assertEqual([n for _, _, n in rows[:3]], [8*M]*3)
        self.assertEqual(rows[0][1], rows[-1][1])
        self.assertEqual(self.db.status()["total"], 0)

    def launch(self, key, fault="ok"):
        # The real pair.run opens both pipes. Only the OS boundary is replaced.
        def spawn(argv, **kw):
            self.assertEqual(self.db.status()["held"], PAIR)
            return subprocess.Popen([sys.executable, "-B", "-S", str(Path(__file__).resolve()),
                                      "worker", argv[-1], str(ARCHIVE), fault], **kw)
        with patch.object(r, "_preflight"), patch.object(r, "_spawn", side_effect=spawn):
            return r.run(self.db, key, self.base / "k2rt-pool")

    def test_run_and_pid_reuse(self):
        self.db.initialize(8*M, PAIR)
        first = self.launch("one")
        self.assertEqual(self.db.status()["total"], 0)
        with self.assertRaises(r.Denied):
            self.launch("one")
        # Same launcher PID, different identity. The old proof cannot free a new hold.
        self.db.reserve("two", PAIR)
        self.assertEqual(r.verify(Path(first["directory"])), first["proof"])
        self.assertEqual(self.db.status()["held"], PAIR)
        with patch.object(r, "_spawn") as spawn, patch.object(r, "_preflight"):
            with self.assertRaises(r.Denied):
                r.run(self.db, "three", self.base / "k2rt-pool")
            spawn.assert_not_called()

    def test_bad_proof(self):
        for fault in ("wait", "destroy", "release", "pid", "crash", "empty", "loader"):
            with self.subTest(fault=fault):
                self.db = r.Ledger(self.base / (fault+".db"))
                self.db.initialize(8*M, PAIR)
                with self.assertRaises((ValueError, BrokenPipeError)):
                    self.launch(fault, fault)
                self.assertEqual(self.db.status()["held"], PAIR)

    def test_archive(self):
        proof = r.verify(ARCHIVE)
        self.assertEqual(proof["result"]["final_sdk_frees"], 2)
        bad = self.base / "stale"
        shutil.copytree(ARCHIVE, bad)
        trace = bad / "pool-pd1/xre.csv"
        trace.write_bytes(trace.read_bytes().replace(b"free,0,", b"free,1,", 1))
        with self.assertRaises(ValueError):
            r.verify(bad)


def fake_worker(pd, root, fault):
    source = root / ("pool-pd%d" % pd)
    owner = json.loads((root/"admission.json").read_bytes())["owners"][pd]
    print(json.dumps(dict(owner, pid=os.getpid())), flush=True)
    if sys.stdin.buffer.read() != b"G":
        return 1
    result = json.loads((source/"result.json").read_bytes())
    result["pid"] = os.getpid()
    trace = (source/"xre.csv").read_bytes()
    if pd == 1:
        if fault == "crash":
            os._exit(74)
        if fault == "empty":
            return 0
        if fault == "wait":
            trace = trace.replace(b"wait,0,", b"wait,1,", 1)
        if fault == "destroy":
            trace = trace.split(b"destroy,")[0]
        if fault in ("pid", "release"):
            result[fault] += 1
    Path("xre.csv").write_bytes(trace)
    if not (pd == 1 and fault == "loader"):
        sys.stderr.buffer.write((source/"stderr.log").read_bytes())
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        sys.exit(fake_worker(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]))
    unittest.main(verbosity=2)
