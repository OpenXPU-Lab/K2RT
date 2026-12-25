# SPDX-License-Identifier: Apache-2.0
"""Exercise the ordinary frontend and runtime inventory without a worker."""
from dataclasses import replace
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from compiler.kl1_model_routes import CONTRACT, nominate
from compiler.portfolio import Limits, digest
from runtime.kl1.operators import inventory
from frameworks.ggml.model.tests.test_trajectories import job
from frameworks.ggml.model.tests.test_frontend import lower


def options(q,revision=None):
    edition = "long" if q.route=="stack-long" else "short"
    rows = inventory() if revision is None else inventory(revision=revision)
    row, = (r for r in rows if r["impl_id"]=="kl1.stack."+edition)
    deps = dict(row["dependencies"])
    images = deps.pop("image_manifest")
    deps.update({row["artifact"]:row["artifact_sha256"],
                 "libggml-base.so.0":digest("base"), "libggml-cpu.so.0":digest("cpu")})
    build,cli = row["proof_sha256"],digest("cli")
    doc = dict(schema="k2rt.kl1.bundle.v1",width=edition,stack=build,cli=cli,dependencies=deps)
    raw = json.dumps(doc).encode()
    installed = {**deps,"k2rt-model":cli,"build.json":build,"image_manifest":images,
                 "bundle.json":sha256(raw).hexdigest()}
    return dict(profile="host",installed=installed,bundle=raw,observed=q.wire)


class ModelRoutes(TestCase):
    limits = Limits("host",frozenset(["pd0"]),frozenset([CONTRACT]),(2<<30,0))

    def test_different_trajectories_and_return_masks(self):
        keys = set()
        for dim,ff in ((64,5632),(128,6144)):
            for mask,dirty in (("all",False),("last",False),("none",False),
                               ("all",True),("last",True)):
                q = job(d=dim,ff=ff,output=mask,dirty=dirty)
                t = nominate(q,self.limits,**options(q))
                self.assertEqual(t["impl_id"],"kl1.stack.short")
                self.assertEqual(len(t["calls"]),25 if dirty else 13)
                self.assertFalse(t["qualified"] or t["deploy"] or t["prefill_only"])
                self.assertIsNone(t["price_ns"])
                self.assertEqual(t["provider_scope"],"subgraph")
                keys.add(t["dispatch_key"])
        self.assertEqual(len(keys),10)

    def test_full_and_generation(self):
        for width in (64,128,129):
            for rev in (("short",) if width==64 else ("short","long")):
                q = lower("stack-"+rev,width)
                t = nominate(q,self.limits,**options(q))
                self.assertEqual(t["impl_id"],"kl1.stack."+rev)
                self.assertEqual(t["calls"][-1][-1],512)
                self.assertEqual(t["capacity"],512)
        ids = set()
        for end,limit in (([1],7),([2],7),([2],8)):
            q = job("stack-generate",prefix=65,end=end,limit=limit)
            t = nominate(q,self.limits,**options(q))
            self.assertTrue(t["prefill_only"])
            self.assertEqual(t["calls"],((0,64,64,0),(64,1,0,1)))
            ids.add(t["dispatch_key"])
        self.assertEqual(len(ids),3)

    def test_exact_bundle_and_calls(self):
        q = job(capacity=512,prefix=129)
        args = options(q)
        t = nominate(q,self.limits,**args)
        self.assertEqual(t["calls"][:3],((0,64,64,0),(64,64,64,0),(128,1,0,1)))
        for field in args["installed"]:
            bad = args["installed"] | {field:digest("other")}
            with self.subTest(field=field), self.assertRaises(ValueError):
                nominate(q,self.limits,**(args|dict(installed=bad)))
        hot = json.dumps(dict(json.loads(args["bundle"]),qkv_tail="queue")).encode()
        changed = args["installed"] | {"bundle.json":sha256(hot).hexdigest()}
        with self.assertRaises(ValueError):
            nominate(q,self.limits,**(args|dict(bundle=hot,installed=changed)))
        for bad in (replace(q,calls=q.calls[:-1]),replace(q,head="other"),
                    replace(q,route="plain"),replace(q,wire=q.wire+" ")):
            with self.assertRaises(ValueError):
                nominate(bad,self.limits,**args)
        for limits in (replace(self.limits,budget=(t["arena"]-1,0)),
                       replace(self.limits,contracts=frozenset(["q4_0-rms-glu-io"])),
                       replace(self.limits,capabilities=frozenset(["pd1"]))):
            with self.assertRaises(ValueError):
                nominate(q,limits,**args)


    def test_retired_qkv_archive_is_rejected(self):
        from compiler.test_model_package import retired_package

        q = job()
        for mode in ("queue", "diagnostic"):
            opts = retired_package(q, mode)
            archived = {k: opts[k] for k in ("profile", "installed", "bundle", "observed")}
            for masks in (None, (0, 0)):
                with self.subTest(mode=mode, masks=masks), self.assertRaises(ValueError):
                    nominate(q, self.limits, revision="qkv-"+mode, masks=masks, **archived)
            # An ordinary package cannot authorize the retired revision either.
            with self.assertRaisesRegex(ValueError, "archive revision"):
                nominate(q, self.limits, revision="qkv-"+mode, **options(q))

    def test_ordinary_active_and_previous_builds_are_distinct(self):
        for q in (job(),lower("stack-long",129)):
            left = nominate(q,self.limits,**options(q))
            opts = options(q,"guarded-release")
            right = nominate(q,self.limits,**opts)
            self.assertEqual(left["artifact_digest"],right["artifact_digest"])
            self.assertEqual(left["dispatch_key"],right["dispatch_key"])
            for field in ("binding_sha256","inventory_digest","build_digest"):
                self.assertNotEqual(left[field],right[field])
            tampered = json.dumps(dict(json.loads(opts["bundle"]),stack=digest("unknown"))).encode()
            changed = opts["installed"] | {"bundle.json":sha256(tampered).hexdigest(),
                                           "build.json":digest("unknown")}
            with self.assertRaises(ValueError):
                nominate(q,self.limits,**(opts|dict(bundle=tampered,installed=changed)))

    def test_new_planner_cannot_grant_an_old_cli_a_new_output_mode(self):
        q = job(prefix=81,capacity=512)
        normal = nominate(q,self.limits,**options(q))
        self.assertEqual(normal["widths"][:2],((0,0),(1,1)))
        with patch.object(type(q),"widths",((0,0),(17,1)),create=True):
            with self.assertRaisesRegex(ValueError,"width drift"):
                nominate(q,self.limits,**options(q))
        for capacity,prefix in ((256,17),(512,81),(256,1)):
            q = job(output="full-last",capacity=capacity,prefix=prefix)
            self.assertEqual(q.verify_plan(q.wire)["selection"],3)
            self.assertEqual(q.widths[-13],((prefix-1)%64+1,1))
            for rev in (None,"guarded-release"):
                with self.assertRaisesRegex(ValueError,"unregistered model CLI"):
                    nominate(q,self.limits,**options(q,rev))

    def test_terminal_is_an_explicit_complete_bundle(self):
        revision = "model-terminal"
        for q in (job(output="full-last"), lower("stack-long",129)):
            opts = options(q,revision)
            # A self-consistent package and a real Stack signature alone do not
            # authenticate a new model CLI, even on the ordinary wide path.
            with self.assertRaisesRegex(ValueError,"unregistered terminal bundle"):
                nominate(q,self.limits,revision=revision,**opts)
            with self.assertRaises(ValueError):
                nominate(q,self.limits,revision=revision,masks=(0,0),**opts)
        q = job(output="full-last")
        with self.assertRaises(ValueError):
            nominate(q,self.limits,revision=revision,**options(q,"guarded-release"))
        from compiler.kl1_model_routes import _TERMINAL
        q = job()
        old = options(q,"guarded-release")
        cli = _TERMINAL["short"][1]
        raw = json.dumps(dict(json.loads(old["bundle"]),cli=cli)).encode()
        old["bundle"] = raw
        old["installed"].update({"bundle.json":sha256(raw).hexdigest(),"k2rt-model":cli})
        with self.assertRaisesRegex(ValueError,"terminal CLI requires its own bundle"):
            nominate(q,self.limits,**old)

    def test_split_head_widths(self):
        # Exercise the positive branch with isolated fixture identities. The
        # production allowlist remains closed to self-declared packages.
        revision = "model-terminal"
        def identity(opts):
            files = opts["installed"]
            return files["bundle.json"],files["k2rt-model"]
        for cap,prefix,dirty in ((256,1,False),(256,17,False),(512,81,True),(512,128,False)):
            q = job(output="full-last",capacity=cap,prefix=prefix,dirty=dirty)
            opts = options(q,revision)
            with patch.dict("compiler.kl1_model_routes._TERMINAL",short=identity(opts)):
                t = nominate(q,self.limits,revision=revision,**opts)
                last = job(output="last",capacity=cap,prefix=prefix,dirty=dirty)
                baseline = nominate(last,self.limits,revision=revision,**options(last,revision))
                self.assertNotEqual(t["dispatch_key"],baseline["dispatch_key"])
                self.assertEqual(t["widths"],((0,0),)*((prefix-1)//64)+
                                 (((prefix-1)%64+1,1),)+((1,1),)*(24 if dirty else 12))
                self.assertIsNone(t["price_ns"])
                self.assertFalse(t["deploy"] or t["qualified"])
                with patch.object(type(q),"widths",((1,1),)):
                    with self.assertRaisesRegex(ValueError,"width drift"):
                        nominate(q,self.limits,revision=revision,**opts)
        q = lower("stack-long",129)
        opts = options(q,revision)
        with patch.dict("compiler.kl1_model_routes._TERMINAL",long=identity(opts)):
            t = nominate(q,self.limits,revision=revision,**opts)
            self.assertEqual(t["impl_id"],"kl1.stack.long")
            self.assertEqual(t["widths"],())
