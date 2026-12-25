# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
import unittest
from unittest.mock import patch
from compiler import registry, portfolio
from compiler.ir import commands as ir
from compiler.ir.program import Program
from compiler.v04 import commands as legacy
from compiler.v04.program import Program as Original
from compiler.v04.packed_math import prepare_weights
from compiler.v04.dataflow import Layer, compile_chain


def graph(catalog=None):
    p = Program(0, catalog=catalog)
    x = p.input(16)
    ctx = p.qkv(x, sequence=8)
    _, a = p.rows(ctx, 32, -4)
    weights = prepare_weights((b"\x00\x3c" + bytes(range(32))) * 32, 32, 32, 16)
    return p.finish(p.project(a, weights), 0, 2, 10, stride=8)


def fixture(commands=None, *, image=None, profile="test"):
    limits = portfolio.Limits('host-fixture',frozenset({'kl1.cl','kl1.sdnn','kl1.simd'}),
                              frozenset({'fixture'}),(1<<30,))
    entries = {}
    for launch in graph().commands if commands is None else commands:
        if not isinstance(launch,ir.Launch):
            continue
        k = launch.kernel
        limits = replace(limits,capabilities=limits.capabilities|k.capabilities)
        op = ir.Operation(launch.owner,k.signature,launch.arguments)
        shape = tuple(v.size for v in launch.arguments if isinstance(v,ir.View))
        scope = portfolio.Op(k.signature.operation,shape,'fixture',portfolio.digest(k.signature))
        storage = portfolio.View('fixture','pd0')
        offer = portfolio.Offer(k.symbol,(scope,),storage,storage,limits.hardware,k.capabilities,
                                'fixture',(sum(shape),),(81,83),portfolio.digest(['fixture',k.symbol]))
        pin = portfolio.digest(['artifact',k.symbol]) if image is None else image(k)
        provider = registry.Provider(op,offer,k,k.symbol,pin,'operator')
        entries[provider.call] = provider
    providers = tuple(entries.values())
    approved = portfolio.digest(registry.manifest(providers,limits,profile))
    return registry.Catalog(providers,limits,profile,approved)


NATIVE = sha256(Path(__file__).read_bytes()).hexdigest()
GRANTS = [dict(pd=i,pci=256,model=0,generation=7,ordinal=i) for i in (0,1)]


class Selection(unittest.TestCase):
    def test_packed_session_uses_the_image_approved_for_the_concrete_layout(self):
        from runtime import packed
        weight = (b"\x00\x3c"+bytes(range(32)))*32
        images = {"compact":b"compact fixture","f16":b"padded fixture"}
        pins = {k:sha256(v).hexdigest() for k,v in images.items()}
        profile = registry.command_profile(NATIVE,GRANTS[:1],"packed","auto",1)
        def session(**kwargs):
            return packed.PackedSession.from_codes(__file__,NATIVE,GRANTS[:1],
                images,bytes(32),1,32,[(weight,32,16)],**kwargs)
        with patch.dict(packed.PINS,pins), patch.object(packed,"Native") as native:
            base, = session(layout="compact").domains
            catalog = fixture(base.commands,image=lambda k:pins["compact"],profile=profile)
            active = session(layout="compact",catalog=catalog)
            chosen, = active.domains
            for field in ("pci","ordinal","model","generation"):
                active.grants[0][field] += 1
                with self.assertRaisesRegex(ValueError,"scope"):
                    active.__enter__()
                active.grants[0][field] -= 1
            active.image = b"changed"
            with self.assertRaisesRegex(ValueError,"image"):
                active.__enter__()
            with self.assertRaisesRegex(ValueError,"scope"):
                session(layout="compact",catalog=catalog,repeats=2)
            self.assertEqual(chosen.commands,base.commands)
            self.assertEqual(chosen.decisions[0]["artifact_digest"],pins["compact"])
            with self.assertRaisesRegex(ValueError,"no approved"):
                session(layout="padded",catalog=catalog)
            with self.assertRaisesRegex(ValueError,"image"):
                session(layout="compact",catalog=fixture(base.commands,profile=profile))
            native.assert_not_called()

    def test_chain_session_requires_both_owners_and_bridge_images(self):
        from runtime import dataflow
        w = prepare_weights((b"\x00\x3c"+bytes(range(32)))*32,32,32,16)
        profile = registry.command_profile(NATIVE,GRANTS,"chain","auto","resident")
        images = {"compact":b"chain image","fast":b"bridge image"}
        pins = {k:sha256(v).hexdigest() for k,v in images.items()}
        def session(**kwargs):
            return dataflow.ChainSession(__file__,NATIVE,GRANTS,images,(Layer(w),Layer(w)),14,
                                         strategy="stripe",**kwargs)
        with patch.dict(dataflow.IMAGES,pins), patch.object(dataflow,"Native") as native:
            baseline = session().streams
            commands = [c for s in baseline for c in s.commands]
            approved = fixture(commands,image=lambda k:pins[dataflow.image_for(k)],profile=profile)
            s = session(catalog=approved)
            streams = s.streams
            s.images["fast"] = b"changed"
            with self.assertRaisesRegex(ValueError,"image"):
                s.__enter__()
            with self.assertRaisesRegex(ValueError,"scope"):
                session(catalog=approved,execution="fenced")
            self.assertEqual([len(s.decisions) for s in streams],[3,3])
            with self.assertRaisesRegex(ValueError,"no approved"):
                session(catalog=fixture(baseline[0].commands,image=lambda k:pins[dataflow.image_for(k)]))
            with self.assertRaisesRegex(ValueError,"image"):
                session(catalog=fixture(commands,image=lambda k:pins["compact"],profile=profile))
            native.assert_not_called()

    def test_program_session_checks_decisions_after_rebasing_the_second_lane(self):
        from runtime import program
        images = {k:k.encode() for k in program.IMAGES}
        pins = {k:sha256(v).hexdigest() for k,v in images.items()}
        profile = registry.command_profile(NATIVE,GRANTS[:1],"program","auto","parallel")
        catalog = fixture(image=lambda k:pins[program.family(k)],profile=profile)
        p = graph(catalog)
        def session(plans,**kwargs):
            return program.ProgramSession(__file__,NATIVE,GRANTS[:1],
                                         images,plans,**kwargs)
        with patch.dict(program.IMAGES,pins), patch.object(program,"Native") as native:
            session((graph(),))
            with self.assertRaisesRegex(ValueError,"scope"):
                session((p,p),policy="twin",catalog=catalog)
            twin = fixture(image=lambda k:pins[program.family(k)],
                           profile=registry.command_profile(NATIVE,GRANTS[:1],"program","auto","twin"))
            paired = graph(twin)
            with patch.object(portfolio.Plan,"invoke",side_effect=AssertionError("repeated lowering")):
                active = session((paired,paired),policy="twin",catalog=twin)
                active.images["rows"] = b"changed"
                with self.assertRaisesRegex(ValueError,"image"):
                    active.__enter__()
            with self.assertRaisesRegex(ValueError,"catalog"):
                session((p,))
            with self.assertRaisesRegex(ValueError,"decision"):
                session((graph(),),catalog=catalog)
            for rows in (p.decisions[:-1],tuple(reversed(p.decisions)),
                         (dict(p.decisions[0],operation=False),*p.decisions[1:])):
                with self.assertRaisesRegex(ValueError,"decision"):
                    session((replace(p,decisions=rows),),catalog=catalog)
            with self.assertRaisesRegex(ValueError,"image"):
                session((graph(fixture(profile=profile)),),catalog=fixture(profile=profile))
            native.assert_not_called()

    def test_standalone_portfolio(self):
        # tools/install_frontends and compiler.platform.package ship only this file.
        from runpy import run_path
        single = run_path(portfolio.__file__)
        def build(api):
            view = api["View"]("plain","local")
            op = api["Op"]("add",(2,),"f32",api["digest"]("add"))
            limits = api["Limits"]("host",frozenset(),frozenset({"exact"}),(16,))
            offer = api["Offer"]("fixture",(op,),view,view,"host",frozenset(),
                                 "exact",(16,),(2,3),api["digest"]("fixture"))
            reg = api["Registry"]()
            reg.register(offer,lambda: op.kind)
            result = reg.choose((op,),view,view,limits)
            self.assertEqual(result.invoke(),("add",))
            return result.record()

        self.assertEqual(build(single),build(vars(portfolio)))
        self.assertIs(registry.Registry,portfolio.Registry)

    def test_compatibility(self):
        self.assertIs(Program,Original)
        self.assertIs(legacy.Operation,ir.Operation)
        self.assertIs(legacy.lower,ir.lower)
        result = graph()
        self.assertFalse(result.decisions)
        catalog = fixture()
        with patch.object(portfolio.Registry,'choose',side_effect=AssertionError('reranked')):
            selected = graph(catalog)
        self.assertEqual(selected.commands,result.commands)
        self.assertEqual([r['impl_id'] for r in selected.decisions],
                         [x.kernel.symbol for x in result.commands if isinstance(x,ir.Launch)])
        self.assertTrue(all(r['catalog']==catalog.approved and r['decision']['score_ns']==83
                            for r in selected.decisions))

    def test_chain_requires_selected_images_on_each_owner(self):
        weights = prepare_weights((b"\x00\x3c"+bytes(range(32)))*32,32,32,16)
        layers = (Layer(weights),Layer(weights))
        def chain(**kwargs):
            return compile_chain(layers,14,(0,1),strategy="stripe",images=("fast",),**kwargs)
        streams = chain()
        self.assertEqual([s.owner for s in streams],[0,1])
        catalog = fixture(tuple(c for s in streams for c in s.commands))
        compiled = chain(catalog=catalog)
        for before,after in zip(streams,compiled,strict=True):
            self.assertEqual(before.commands,after.commands)
            self.assertEqual([c.kernel.symbol for c in after.commands if isinstance(c,ir.Launch)],
                             [r["impl_id"] for r in after.decisions])
            self.assertEqual(len(after.decisions),3)
        with self.assertRaisesRegex(ValueError,"no approved"):
            chain(catalog=fixture(streams[0].commands))
        with self.assertRaisesRegex(ValueError,"no approved"):
            compile_chain(layers,14,(0,1),strategy="stripe",catalog=catalog)
        with self.assertRaisesRegex(ValueError,"frozen"):
            chain(catalog=[])

    def test_bridge_selection_respects_a_frozen_default_before_lowering(self):
        from compiler.v04.dataflow import DYNAMIC, DYNAMIC_FAST, DYNAMIC_MAX, FIXED, FAST
        w = prepare_weights((b"\x00\x3c"+bytes(range(32)))*128,64,64,16)
        for shift,ordered in ((0,(FIXED,FAST)),(None,(DYNAMIC,DYNAMIC_FAST,DYNAMIC_MAX))):
            layers = (Layer(w,shift),Layer(w))
            def chain(images, catalog=None):
                stream, = compile_chain(layers,7,(0,),images=images,catalog=catalog)
                return stream
            baseline = chain(())
            all_images = ("fast","dynamic_fast","dynamic_max")
            preferred = chain(all_images)
            self.assertEqual(preferred.commands[1].kernel,ordered[-1])
            with patch.object(portfolio.Registry,"select",wraps=portfolio.Registry.select) as select:
                default = fixture(baseline.commands)
                select.reset_mock()
                chosen = chain(all_images,default)
                self.assertEqual(chosen.commands,baseline.commands)
                self.assertEqual(chosen.commands[1].kernel,ordered[0])
                select.assert_called_once()
            with self.assertRaisesRegex(ValueError,"ambiguous"):
                chain(all_images,fixture(baseline.commands+preferred.commands))

    def test_cannot_substitute_an_unlinked_kernel(self):
        defaults = fixture()
        provider,*others = defaults.providers
        wrong = replace(provider,kernel=replace(provider.kernel,symbol="not_installed"))
        entries = (wrong,*others)
        pin = portfolio.digest(registry.manifest(entries,defaults.limits,defaults.profile))
        with self.assertRaisesRegex(ValueError,"installed"):
            graph(registry.Catalog(entries,defaults.limits,defaults.profile,pin))

    def test_card_binds_after_reduction_and_scale_packing(self):
        from struct import pack
        from compiler.v04.packed_graph import compile_card
        from compiler.v04.packed_math import pack_activation_codes

        codes = pack_activation_codes(bytes(96),1,96,19,layout="compact")
        weights = prepare_weights((pack("<e",1/32)+bytes([0xe1])*16)*3*113,113,96,19)
        def card(policy,**kwargs):
            d, = compile_card(codes,(weights,),(0,),reduction=policy,**kwargs)
            return d
        approved = {}
        for policy,nbytes in (("ordered",768),("tree",768),("shared",256)):
            baseline = card(policy)
            approved[policy] = fixture(baseline.commands)
            chosen = card(policy,catalog=approved[policy])
            self.assertEqual(chosen.commands,baseline.commands)
            self.assertEqual(chosen.commands[0].arguments[2].size,nbytes)
            decision, = chosen.decisions
            self.assertEqual(decision["catalog"],approved[policy].approved)
        for policy in approved:
            for other in approved:
                if policy != other:
                    with self.assertRaisesRegex(ValueError,"no approved"):
                        card(policy,catalog=approved[other])

    def test_scope(self):
        catalog = fixture()
        p,*rest = catalog.providers
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            replace(catalog,providers=(p,p))
        for wrong in (replace(p,impl_id='other'),replace(p,artifact_digest='0'*64),
                      replace(p,offer=replace(p.offer,proof='1'*64)),
                      replace(p,operation=replace(p.operation,owner=1)),
                      replace(p,kernel=replace(p.kernel,symbol='unknown'))):
            with self.assertRaises(ValueError):
                replace(catalog,providers=(wrong,*rest))
        for wrong in (dict(profile='other'),dict(limits=replace(catalog.limits,budget=(0,))),
                      dict(limits=replace(catalog.limits,contracts=frozenset({'other'})))):
            with self.assertRaises(ValueError):
                replace(catalog,**wrong)
        # A different operation is never remapped to the old kernel list.
        with self.assertRaisesRegex(ValueError,'device capability'):
            ir.lower((p.operation,),catalog,{},{})
        with self.assertRaisesRegex(ValueError,'no approved'):
            ir.lower((replace(p.operation,arguments=()),),catalog,{},{})

    def test_no_retry(self):
        catalog = fixture()
        with patch.object(portfolio.Plan,'invoke',side_effect=RuntimeError('submission stopped')) as invoke:
            with self.assertRaisesRegex(RuntimeError,'submission stopped'):
                graph(catalog)
            invoke.assert_called_once()

    def test_legacy_priority(self):
        sig = ir.Signature('span',('f32',),('plain',))
        k = ir.Kernel(sig,'z',(ir.BUFFER,ir.U32),4,16,frozenset(),lambda s:(4*s[0],))
        op = ir.Operation(0,sig,(ir.View(0,0,0,128),32))
        options = [k,replace(k,symbol='a'),replace(k,cost=-1,pointer_spans=lambda s:(129,))]
        with patch.object(portfolio.Registry,'select',wraps=portfolio.Registry.select) as select:
            actual = legacy.lower([op],options,{(0,0):128},{})
            self.assertEqual(actual,(ir.Launch(0,options[1],op.arguments),ir.Wait(0)))
            select.assert_called_once()


if __name__=='__main__':
    unittest.main()
