# SPDX-License-Identifier: Apache-2.0
"""Use reviewed linkage inputs with synthetic CLI identities. No executable is run."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from compiler.kl1_model_routes import CONTRACT, PackageApproval, bind_command, nominate
from compiler.portfolio import Limits, digest
from compiler.test_kl1_model_routes import job, lower, options
from runtime.dense_q4.build_stack import LINKAGE, linkage_digest
from runtime.kl1 import operators
from frameworks.ggml.model.tests.test_frontend import prefill_line

LIMITS = Limits("host",frozenset(["pd0"]),frozenset([CONTRACT]),(2<<30,0))


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n").encode()


def package(q, *, edition="short", cli="new-cli", capabilities=None,
            hook=digest("guard")):
    revision = "model-terminal"
    path = Path(operators.__file__).parent/"evidence"/f"{revision}-{edition}.json"
    build = json.loads(path.read_bytes())
    build["linkage_schema"] = LINKAGE
    build["linkage"] = linkage_digest(build)
    raw = encode(build)
    args = options(q,revision)
    doc = json.loads(args["bundle"])
    doc.update(stack=sha256(raw).hexdigest(),cli=digest(cli),cxx="test",rustc="test",
               hook=hook,deploy=False,device_qualified=False)
    if capabilities is not None:
        doc["capabilities"] = capabilities
    bundle = encode(doc)
    sha = sha256(bundle).hexdigest()
    cmds = {"--audit","--audit512","--decode"}
    cmds = cmds | {"--full","--wide","--feedback"} if edition=="short" else {"--wide"}
    approval = PackageApproval(sha,frozenset(cmds),full_last=edition=="short")
    args["installed"].update({"bundle.json":sha,"build.json":doc["stack"],"k2rt-model":doc["cli"]})
    return dict(args,bundle=bundle,build=raw,approval=approval,masks=None)


def retired_package(q, mode, *, strip_metadata=False):
    """Use original trial build bytes and a freshly approved synthetic wrapper."""
    path = Path(operators.__file__).parent/"evidence"/f"qkv-{mode}-short.json"
    raw = path.read_bytes()
    build = json.loads(raw)
    opts = package(q)
    doc = json.loads(opts["bundle"])
    deps = doc["dependencies"]
    deps["libk2rt_dense_q4.so"] = build["dense"]
    doc["stack"] = sha256(raw).hexdigest()
    if strip_metadata:
        # Give the old ELF the normal build shape, with a freshly calculated linkage.
        build = json.loads(opts["build"]) | {"dense": build["dense"], "builds": build["builds"]}
        build["linkage"] = linkage_digest(build)
        raw = encode(build)
        doc["stack"] = sha256(raw).hexdigest()
    else:
        doc["qkv_tail"] = mode
    bundle = encode(doc)
    signed = sha256(bundle).hexdigest()
    installed = opts["installed"] | deps | {"build.json": doc["stack"], "bundle.json": signed}
    approval = PackageApproval(signed, frozenset({"--audit"}))
    return dict(opts, bundle=bundle, installed=installed, build=raw, approval=approval)


def corpus_binding(q, **kw):
    opts = package(q,**(dict(capabilities=["corpus512"],hook=digest("guard"))|kw))
    installed = opts["installed"]
    grant = PackageApproval(installed["bundle.json"],frozenset({"--corpus"}),
                            capabilities=frozenset({"corpus512"}))
    return dict(opts,approval=grant,observed=prefill_line(q),inspection=q.inspection,
                inspected_cli=installed["k2rt-model"],scores="scores",hidden="hidden",bdf="pd")


class Packages(TestCase):
    def test_binding_requires_acceptance_header_for_current_stack(self):
        audit = job()
        long = lower("stack-long", 128)
        for q, edition in ((audit, "short"), (long, "long")):
            with self.subTest(edition=edition):
                opts = package(q, edition=edition, hook=None)
                if edition == "long":
                    opts["observed"] = prefill_line(q)
                ticket = nominate(q, LIMITS, **opts)
                self.assertFalse(ticket["historical"])
                with self.assertRaisesRegex(ValueError, "acceptance header"):
                    bind_command(q, LIMITS, **opts, inspection=q.inspection,
                                 inspected_cli=ticket["executable"], scores="s", hidden="h", bdf="pd")

    def test_card_budget_covers_external_buffers_and_excludes_ranks(self):
        from runtime.reservations.reserve import Ledger, Denied, run_model
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as root:
            ledger = Ledger(Path(root)/"card")
            page = 128 << 10
            ledger.initialize(12000*page, {0:10000*page, 1:10000*page})
            q = job(output="full-last")
            inputs = package(q)
            plans = dict(inspection=q.inspection, inspected_cli=inputs["installed"]["k2rt-model"],
                         scores="s", hidden="h", bdf=ledger.bdf, **inputs)
            ticket, argv, env = bind_command(q,LIMITS,**plans)
            pool = (ticket["arena"]+page-1)//page
            self.assertLess(pool,9500)
            self.assertGreater(pool,1)
            def snapshot():
                self.assertEqual(ledger.status()["total"],12000*page)
                return 10000
            def execute(command, args, additions):
                self.assertEqual((args, additions),(argv,env))
                self.assertEqual(command["command_sha256"],ticket["command_sha256"])
                self.assertEqual(command["pool_pages"],pool)
                self.assertEqual(command["limit_pages"],9500)
                with self.assertRaises(Denied):
                    ledger.reserve("competitor",{1:page})
                return dict(request=command["request"], command_sha256=command["command_sha256"],
                            closed=True, idle=True, rc=0, receipt_sha256="a"*64)
            def run(key, *, limit=9500, inspect=snapshot, callback=execute, **overrides):
                return run_model(ledger,key,q,LIMITS,page_bytes=page,limit_pages=limit,
                                 margin_pages=500,inspect_free=inspect,run_checked=callback,
                                 **(plans|overrides))
            with self.assertRaises(ValueError):
                run("no-room",limit=pool)
            with self.assertRaises(ValueError):
                run("wrong-card",bdf="0000:02:00.0")
            with self.assertRaises(ValueError):
                run("over-compiler",limit=(LIMITS.budget[0]//page)+1)
            with self.assertRaises(Denied):
                run("over-domain",limit=10001)
            for idx, free in enumerate([9999,True,10000.0,None]):
                with self.assertRaises(ValueError):
                    run("before"+str(idx),inspect=lambda:free,callback=lambda *a:self.fail())
                self.assertEqual(ledger.status()["total"],0)
            result=run("clean")
            self.assertEqual(result["outcome"],"verified")
            self.assertEqual(ledger.status()["total"],0)
            with self.assertRaises(Denied):
                run("clean")
            ledger.reserve("partner",{1:page})
            with self.assertRaises(Denied):
                run("conflict",inspect=lambda:self.fail())

    def test_unconfirmed_model_exit_stays_charged(self):
        from runtime.reservations.reserve import Ledger, Denied, run_model
        from tempfile import TemporaryDirectory
        for fault in ("raise","wrong","close","idle","rc","request","proof"):
            with self.subTest(fault=fault),TemporaryDirectory() as root:
                ledger=Ledger(Path(root)/"budget")
                ledger.initialize(2<<30,{0:2<<30})
                q=job()
                opts=package(q)
                calls=[]
                def execute(command, *_):
                    calls.append(command["command_sha256"])
                    if fault=="raise":raise ValueError("uncertain")
                    receipt=dict(request="once",command_sha256=calls[0],closed=True,idle=True,
                                 rc=0,receipt_sha256="a"*64)
                    receipt.update(dict(wrong=dict(command_sha256="0"*64),close=dict(closed=1),
                                        idle=dict(idle=False),rc=dict(rc=False),request=dict(request="other"),
                                        proof=dict(receipt_sha256=""))[fault])
                    return receipt
                with self.assertRaises(ValueError):
                    run_model(ledger,"once",q,LIMITS,page_bytes=128<<10,limit_pages=12288,
                              margin_pages=64,inspect_free=lambda:16000,run_checked=execute,
                              bdf=ledger.bdf,inspection=q.inspection,
                              inspected_cli=opts["installed"]["k2rt-model"],scores="s",hidden="h",**opts)
                self.assertEqual(len(calls),1)
                self.assertEqual(ledger.status()["total"],2<<30)
                with self.assertRaises(Denied):
                    ledger.reserve("repeat",{0:64})

    def test_one_cold_owner_for_independent_corpus_blocks(self):
        arenas, keys = set(), set()
        for n in (1,2,12):
            q = lower("stack-corpus",128,tail=512*(n-1))
            opts = corpus_binding(q)
            ticket,argv,env = bind_command(q,LIMITS,**opts)
            self.assertEqual(argv,("k2rt-model","corpus","--corpus","pd","m","i","scores","hidden"))
            self.assertEqual(env,dict(CORPUS_PLAN=opts["observed"],
                                      GRAPH73_MODEL_SHA256=q.model_sha256,
                                      GRAPH73_INPUT_SHA256=q.input_sha256))
            self.assertEqual(ticket["calls"],tuple((i,128,0,i+128) for i in range(0,512,128))*n)
            self.assertEqual((ticket["capacity"],ticket["impl_id"]),(512,"kl1.stack.short"))
            self.assertTrue(ticket["cold_owner_required"])
            self.assertFalse(ticket["qualified"] or ticket["deploy"] or ticket["historical"])
            self.assertIsNone(ticket["price_ns"])
            arenas.add(ticket["arena"])
            keys.add(ticket["dispatch_key"])
        self.assertEqual((len(arenas),len(keys)),(1,3))
        with self.assertRaises(ValueError):
            bind_command(q,replace(LIMITS,budget=(ticket["arena"]-1,0)),**opts)
        other = lower("stack-corpus",128,tail=512*(n-1),first=1)
        updated,_,_ = bind_command(other,LIMITS,**opts)
        self.assertNotEqual(updated["command_sha256"],ticket["command_sha256"])
        self.assertNotEqual(updated["dispatch_key"],ticket["dispatch_key"])

    def test_corpus_capability_is_exclusive_and_requires_a_current_package(self):
        q = lower("stack-corpus",128)
        opts = corpus_binding(q)
        grant = opts["approval"]
        for change in (dict(commands=frozenset({"--wide","--corpus"})),
                       dict(commands=frozenset({"--wide"})),dict(full_last=True),
                       dict(capabilities=frozenset()),dict(bundle_sha256=digest("old"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bind_command(q,LIMITS,**(opts|dict(approval=replace(grant,**change))))
        for caps in (None, [], ["wide1024","wide768"], ["corpus512"]*2, "corpus512"):
            with self.subTest(caps=caps), self.assertRaises(ValueError):
                bind_command(q,LIMITS,**corpus_binding(q,capabilities=caps))
        with self.assertRaises(ValueError):
            bind_command(q,LIMITS,**corpus_binding(q,hook=None))
        with self.assertRaises(ValueError):
            nominate(q,LIMITS,**options(q,"guarded-release"))
        old = lower("stack-short",128)
        with self.assertRaises(ValueError):
            nominate(old,LIMITS,**package(old,capabilities=["corpus512"]))
        # Re-signing the wrapper cannot give the old terminal executable a new protocol.
        cli = "514bfb53d5742b2b7f03fa6eaf5a1edd36e198298f3afdfbe730a160ff82590c"
        raw = encode(json.loads(opts["bundle"])|dict(cli=cli))
        sha = sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError,"capabilities"):
            bind_command(q,LIMITS,**(opts|dict(bundle=raw,inspected_cli=cli,
                approval=replace(grant,bundle_sha256=sha),
                installed=opts["installed"]|{"k2rt-model":cli,"bundle.json":sha})))

    def test_corpus_requires_the_original_block_order_and_exact_inspection(self):
        q = lower("stack-corpus",128,tail=512)
        opts = corpus_binding(q)
        for change in (dict(observed=prefill_line(lower("stack-corpus",128))),
                       dict(observed=opts["observed"]+" "),dict(inspection=lower("stack-short",128).inspection),
                       dict(inspected_cli=digest("wrong")),dict(masks=(0,0)),dict(steps="trace"),
                       dict(hidden="scores"),dict(scores="i"),dict(hidden="m")):
            with self.subTest(fields=tuple(change)),self.assertRaises(ValueError):
                bind_command(q,LIMITS,**(opts|change))
        for calls in (q.calls[:4], q.calls[::-1], q.calls[:4]+((512,128,0,640),)+q.calls[5:]):
            with self.assertRaises(ValueError):
                bind_command(replace(q,calls=calls),LIMITS,**opts)
        for fields in (dict(blocks=0),dict(blocks=True),dict(blocks=13),dict(blocks=1),
                       dict(selection=1),dict(dirty=1),dict(capacity=1024),dict(edition="long")):
            doc = json.loads(q.wire)|fields
            bad = replace(q,wire=encode(doc).decode().rstrip())
            with self.subTest(fields=fields),self.assertRaises(ValueError):
                bind_command(bad,LIMITS,**(opts|dict(observed=prefill_line(bad))))

    def test_long_capabilities_cannot_be_inferred_or_relabelled(self):
        caps = ["wide1024","wide768"]
        q = lower("stack-long",128)
        old = package(q,edition="long")
        approval = replace(old["approval"],capabilities=frozenset(caps))
        with self.assertRaises(ValueError):
            nominate(q,LIMITS,**(old|dict(approval=approval)))
        for wrong in ([],caps[:1],caps[::-1],caps*2,caps+["extra"],"wide768"):
            with self.subTest(flags=wrong),self.assertRaises(ValueError):
                nominate(q,LIMITS,**package(q,edition="long",capabilities=wrong))
        short = lower("stack-short",128)
        with self.assertRaises(ValueError):
            nominate(short,LIMITS,**package(short,capabilities=caps))
        extended = package(q,edition="long",capabilities=caps)
        # A new CLI still handles the original 512 profile without extra rights.
        self.assertEqual(nominate(q,LIMITS,**extended)["capacity"],512)
        for flags in (set(caps),frozenset({"wide256"}),None):
            with self.assertRaises(ValueError):
                nominate(q,LIMITS,**(extended|dict(approval=replace(extended["approval"],capabilities=flags))))
        cli = "5a23281c0580e18358bf0cf1922c3b2f1b693fde02df97dafe51d07b13c86b4b"
        raw = encode(json.loads(extended["bundle"])|dict(cli=cli))
        sha = sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError,"capabilities"):
            nominate(q,LIMITS,**(extended|dict(bundle=raw,approval=replace(approval,bundle_sha256=sha),
                installed=extended["installed"]|{"k2rt-model":cli,"bundle.json":sha})))

    def test_explicit_long_capacity_only_for_that_exact_bundle_and_protocol(self):
        caps = ["wide1024","wide768"]
        for capacity in (768,1024):
            for m in (128,129):
                q = lower("stack-long",m,p=capacity,cap=capacity)
                opts = package(q,edition="long",capabilities=caps)
                a = opts["approval"]
                approved = replace(a,capabilities=frozenset({f"wide{capacity}"}))
                opts.update(approval=approved,observed=prefill_line(q))
                out = dict(scores="scores",hidden="hidden",bdf="pd")
                inspected = dict(inspection=q.inspection,inspected_cli=opts["installed"]["k2rt-model"])
                ticket,argv,env = bind_command(q,LIMITS,**opts,**inspected,**out)
                self.assertEqual((argv,env),q.command(**out,observed=opts["observed"]))
                self.assertEqual((ticket["capacity"],ticket["command"]),(capacity,"--wide"))
                self.assertEqual(ticket["calls"][-1][1],capacity%m or m)
                self.assertTrue(ticket["cold_owner_required"])
                self.assertFalse(ticket["deploy"] or ticket["qualified"] or ticket["historical"])
                self.assertIsNone(ticket["price_ns"])
                for bad in (a,replace(a,capabilities=frozenset(caps)-approved.capabilities),
                            replace(approved,bundle_sha256=digest("other"))):
                    with self.assertRaises(ValueError):
                        nominate(q,LIMITS,**(opts|dict(approval=bad)))
                with self.assertRaises(ValueError):
                    nominate(q,LIMITS,**package(q,edition="long"))
                with self.assertRaises(ValueError):
                    nominate(q,LIMITS,**options(q,"guarded-release"))
                with self.assertRaises(ValueError):
                    nominate(q,replace(LIMITS,budget=(ticket["arena"]-1,0)),**opts)
                with self.assertRaises(ValueError):
                    bind_command(q,LIMITS,**(opts|dict(observed=q.wire)),**inspected,**out)

    def test_bound_execution_arguments_are_the_original_commands(self):
        for q in (job(output="full-last"),job(capacity=512),
                  job("stack-generate",end=[2],limit=7),job("stack-feedback",end=[2],limit=7),
                  lower("stack-short",64),lower("stack-short",128),lower("stack-long",129)):
            opts = package(q,edition="long" if q.route=="stack-long" else "short")
            if q.route in ("stack-short","stack-long"):
                opts["observed"]=prefill_line(q)
            out = dict(scores="s",hidden="h",bdf="pd")
            if q.end_ids:
                out["steps"]="steps"
            if q.route=="stack-feedback":
                out["fixed"]=("fs","fh","ft")
            stamp = dict(inspection=q.inspection,inspected_cli=opts["installed"]["k2rt-model"])
            t,argv,env = bind_command(q,LIMITS,**opts,**stamp,**out)
            self.assertEqual((argv,env),q.command(**out,observed=opts["observed"]))
            self.assertEqual(argv[2],t["command"])
            self.assertFalse(t["historical"] or t["deploy"] or t["qualified"])
            second,_,_ = bind_command(q,LIMITS,**opts,**stamp,**(out|{"scores":"other"}))
            self.assertEqual(second["binding_sha256"],t["binding_sha256"])
            self.assertNotEqual(second["command_sha256"],t["command_sha256"])

    def test_plan_process_and_live_package_are_one_identity(self):
        q = lower("stack-short",129)
        args = package(q)
        args.update(inspection=q.inspection,inspected_cli=args["installed"]["k2rt-model"],
                    scores="s",hidden="h",bdf="pd",observed=prefill_line(q))
        for patch in (dict(inspection=lower("stack-short",128).inspection),
                      dict(inspected_cli=digest("other")),dict(observed=q.wire),
                      dict(approval=None,build=None),dict(hidden="s"),dict(bdf=""),
                      dict(scores=""),dict(inspection=None)):
            with self.subTest(keys=tuple(patch)),self.assertRaises(ValueError):
                bind_command(q,LIMITS,**(args|patch))
    def test_one_selector_across_builds(self):
        for q,op in ((job(output="full-last"),"--audit"), (job(capacity=512),"--audit512"),
                     (job("stack-generate",end=[2],limit=7),"--decode"),
                     (job("stack-feedback",end=[2],limit=7),"--feedback"),
                     (lower("stack-short",64),"--full"), (lower("stack-short",129),"--wide"),
                     (lower("stack-long",128),"--wide")):
            edition = "long" if q.route=="stack-long" else "short"
            keys = set()
            bindings = set()
            for cli in ("a","b"):
                kwargs = package(q,edition=edition,cli=cli)
                ticket = nominate(q,LIMITS,**kwargs)
                self.assertEqual(ticket["command"],op)
                self.assertEqual(ticket["prefill_only"],op in ("--decode","--feedback"))
                self.assertFalse(ticket["historical"] or ticket["deploy"] or ticket["qualified"])
                self.assertIsNone(ticket["price_ns"])
                keys.add(ticket["dispatch_key"])
                bindings.add(ticket["binding_sha256"])
            self.assertEqual((len(keys),len(bindings)),(1,2))

    def test_deny_partial_or_unapproved_package(self):
        q = job(output="full-last")
        args = package(q)
        a = args["approval"]
        for patch in (dict(approval=None),dict(build=None),dict(revision="model-terminal"),
                      dict(build=args["build"]+b" "),
                      dict(approval=replace(a,bundle_sha256=digest("other"))),
                      dict(approval=replace(a,commands=frozenset({"--decode"}),full_last=False)),
                      dict(approval=replace(a,full_last=False))):
            with self.subTest(case=tuple(patch)),self.assertRaises(ValueError):
                nominate(q,LIMITS,**(args|patch))
        for key in args["installed"]:
            with self.subTest(file=key),self.assertRaises(ValueError):
                nominate(q,LIMITS,**(args|dict(installed=args["installed"]|{key:digest("other")})))
        for patch in (dict(device_qualified=True),dict(deploy=1),dict(debug=True),
                      dict(hook="bad"),dict(qkv_tail="diagnostic")):
            raw = encode(dict(json.loads(args["bundle"]),**patch))
            sha = sha256(raw).hexdigest()
            with self.assertRaises(ValueError):
                nominate(q,LIMITS,**(args|dict(bundle=raw,approval=replace(a,bundle_sha256=sha),
                    installed=args["installed"]|{"bundle.json":sha})))

    def test_archives_do_not_authorize_current_requests(self):
        q = job()
        opts = options(q,"guarded-release")
        self.assertTrue(nominate(q,LIMITS,**opts)["historical"])
        args = package(q)
        for op in ("--audit512","--wide","--full","--feedback","--decode"):
            grant = replace(args["approval"],commands=frozenset({op}),full_last=False)
            with self.assertRaises(ValueError):
                nominate(q,LIMITS,**(args|dict(approval=grant)))
        path = Path(operators.__file__).parent/"evidence/guarded-release-short.json"
        bad = replace(args["approval"],bundle_sha256=opts["installed"]["bundle.json"])
        with self.assertRaises(ValueError):
            nominate(q,LIMITS,**opts,build=path.read_bytes(),approval=bad)

    def test_retired_trial_packages_are_rejected(self):
        q = job()
        for mode in ("queue", "diagnostic"):
            original = retired_package(q, mode)
            for patch in ({}, {"masks": (0, 0)}, {"revision": "qkv-"+mode}):
                with self.subTest(mode=mode, patch=patch), self.assertRaises(ValueError):
                    nominate(q, LIMITS, **(original | patch))
            repacked = retired_package(q, mode, strip_metadata=True)
            for opts, reason in ((original, "trial metadata"), (repacked, "retired Stack Dense library")):
                with self.assertRaisesRegex(ValueError, reason):
                    bind_command(q, LIMITS, **opts, inspection=q.inspection,
                                 inspected_cli=opts["installed"]["k2rt-model"],
                                 scores="s", hidden="h", bdf="pd")

    def test_trial_metadata_and_masks_rejected_for_ordinary_package(self):
        q = job()
        opts = package(q)
        for metadata in (dict(qkv_tail=None), dict(policy=None), dict(masks=None),
                         dict(queue_sources={}), dict(base_recipe=digest("base"))):
            bundle = encode(json.loads(opts["bundle"]) | metadata)
            signed = sha256(bundle).hexdigest()
            installed = opts["installed"] | {"bundle.json": signed}
            approval = replace(opts["approval"], bundle_sha256=signed)
            with self.subTest(metadata=metadata), self.assertRaisesRegex(ValueError, "trial metadata"):
                nominate(q, LIMITS, **(opts | dict(bundle=bundle, installed=installed, approval=approval)))
        for masks in ((0, 0), (False, 0), (), 0):
            with self.subTest(masks=masks), self.assertRaisesRegex(ValueError, "trial masks"):
                nominate(q, LIMITS, **(opts | dict(masks=masks)))
