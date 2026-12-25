#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests generate complete-shaped synthetic new receipts, never site results."""

from copy import deepcopy
import hashlib
import math
from pathlib import Path
import unittest
import sys
from tempfile import TemporaryDirectory


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k2rt_quality import triad as p


def stats(cpu, device, kl, lim, sq, count, vocab):
    delta = (device-cpu)/count
    return dict(delta_log_ppl=delta, mean_kl=kl/count, kl_max=kl/count, max_abs=lim, nll_abs_max=abs(delta),
                rmse=math.sqrt(sq/(count*vocab)), abs_log_ppl_envelope=2*lim, mean_kl_envelope=min(2*lim,.5*lim*lim))


def fixture(tag):
    _, model, seq, tokens, vocab, _, layers, route = p.MODELS[tag]
    blocks, tail = divmod(tokens, 512)
    total = blocks*255
    starts = (0, *range(1, blocks, 12))
    rows = [[first, 1 if first == 0 else min(12, blocks-first), 0, 0, 0, 0, 0, 0] for first in starts]
    if tag == 'm':
        source = p.history()
        rows = source['rows']
        cpu = p.replay(source)['cpu']['mean_nll']
    else:
        cpu = 2.5
        for row in rows:
            n = row[1]
            row[2:] = [cpu*255*n, (cpu+.01)*255*n, .01*255*n, 245*n, .2, .003*255*n*vocab]
    chart = []
    methods = {}
    for first, n, base, dev, kl, agree, lim, sq in rows:
        mode = ('paired' if first == 0 else 'reuse-stock') if tag == 'm' else 'fresh'
        methods[mode] = methods.get(mode, 0)+n
        same = mode == 'reuse-stock' or tag == 'l'
        stock = stats(base, dev, kl, lim, sq, 255*n, vocab)
        native = stats(base, dev+(.025 if mode == 'paired' else 0), kl, lim, sq, 255*n, vocab)
        for chunk in range(first, first+n):
            matched, agree = min(255, agree), max(0, agree-255)
            chart.append(dict(chunk=chunk, targets=255, first_target=512*chunk+257, method=mode,
                              stock_native_exact=same, stock=dict(stock), native=dict(native),
                              top1=dict(both=matched, stock_only=0, native_only=0, neither=255-matched),
                              stock_native_top1_disagreements=[0, 0 if same else 255-matched]))
    extrema, envelopes, pairs = {}, {}, {}
    for role in p.ROLES:
        extrema[role] = {}
        for field, key in p.EXTREMA.items():
            best = sorted(chart, key=lambda x: (x[role][key], -x['chunk']), reverse=True)[:8]
            extrema[role][field] = [dict(value=x[role][key], target_position=x['first_target'], chunk=x['chunk'], position=256,
                                        target_nll_delta=x[role]['delta_log_ppl']) for x in best]
        avg = lambda key: math.fsum(x[role][key] for x in chart)/blocks
        envelopes[role] = {key: avg(key) for key in p.ENVELOPES}
        delta = avg('delta_log_ppl')
        agree = sum(x['top1']['both'] for x in chart)
        pairs[role] = dict(mean_nll=cpu+delta, ppl=math.exp(cpu+delta), delta_log_ppl=delta, mean_kl=avg('mean_kl'),
                           top1_agree=agree, top1_rate=agree/total, max_abs=max(x[role]['max_abs'] for x in chart),
                           rmse=math.sqrt(math.fsum(x[role]['rmse']**2 for x in chart)/blocks))
    co = dict(schema='wiki57-live-summary-v1', complete=True, corpus_sha256=p.CORPUS,
              protocol=p.PROTOCOL, model_sha256=model, sequence_sha256=seq, tokens=tokens, chunks=blocks,
              targets=total, unscored_tail=tail, cpu=dict(mean_nll=cpu, ppl=math.exp(cpu)), **pairs, methods=methods,
              stock_native_identical_chunks=sum(x['stock_native_exact'] for x in chart))
    calls = 7*layers*blocks
    route_proof = dict(calls=calls, dense=calls, prepared=0, graphs=blocks, weights=2 if route=='56d' else 0,
                       roots=1 if route=='56d' else 0, peak_scratch=512 if route=='56d' else 0,
                       captures=1 if route=='56d' else 0, launches=10, peak_mib=4.125)
    pin = lambda name: hashlib.sha256(f'{name} {tag}'.encode()).hexdigest()
    coverage = dict(cpu=dict(launches=0, peak_mib=0), native=route_proof)
    if tag != 'm':
        coverage['stock'] = dict(launches=5, peak_mib=4.125)
    triad = dict(**deepcopy(co), deploy=False, route=route, contract=pin('contract'), manifest=pin('manifest'),
                 evidence=pin('evidence'), loader={k: pin(k) for k in coverage}, coverage=coverage)
    positions = dict(schema='wiki57-position-chart-v1', cohort=co, chunks=chart,
                     top1={key: sum(x['top1'][key] for x in chart) for key in p.TOP1}, extremes=extrema,
                     stock_native_top1_disagreements=[0, sum(x['stock_native_top1_disagreements'][1] for x in chart)],
                     mean_envelopes=envelopes)
    return triad, positions


def reject(fn, why):
    try:
        fn()
    except ValueError as exc:
        assert why in str(exc), exc
    else:
        raise AssertionError(f'accepted {why}')


def exercise():
    samples = {tag: fixture(tag) for tag in p.MODELS}
    models = {tag:p.model_report(tag,*pair) for tag,pair in samples.items()}
    assert models["m"]["proof_methods"] == {"paired":1, "reuse-stock":558}
    tiny = models["t"]["same_gguf_protocol"]["observed_stock_native"]
    assert tiny["paired_statistics_equal"] is True
    assert tiny["full_fp32_score_bytes_equal"] is False
    assert models["l"]["same_gguf_protocol"]["observed_stock_native"]["full_fp32_score_bytes_equal"]
    assert models["t"]["cpu_device_fp32_exactness"] == "unreported"
    reject(lambda: p.verify_pair('t', *samples['l']), 'wrong research scope')
    for tag, mutate, why in (
            ('t', lambda t,c: c['chunks'].pop(), 'partial'),
            ('t', lambda t,c: c['chunks'][1].update(first_target=257), 'integer metric or geometry'),
            ('t', lambda t,c: c['chunks'][2].update(stock_native_exact=True), 'within one shard'),
            ('t', lambda t,c: c['chunks'][0].update(method='paired'), 'historical/fresh'),
            ('t', lambda t,c: c['chunks'][0]['native'].update(mean_kl=.5), 'exceeds its envelope'),
            ('t', lambda t,c: c['chunks'][0].update(stock_native_top1_disagreements=[0, 255]), 'Top1 range'),
            ('t', lambda t,c: t['coverage']['native'].update(calls=0), 'projection coverage'),
            ('t', lambda t,c: t.update(protocol='wrong'), 'geometry differs'),
            ('l', lambda t,c: c['chunks'][0]['native'].update(mean_kl=0), 'unequal statistics'),
            ('l', lambda t,c: c['extremes']['stock']['kl'][0].update(target_position=12), 'integer metric or geometry'),
            ('l', lambda t,c: c['mean_envelopes']['stock'].update(mean_kl_envelope=0), 'envelope differs'),
            ('m', lambda t,c: (t['cpu'].update(mean_nll=3,ppl=math.exp(3)), c['cohort']['cpu'].update(mean_nll=3,ppl=math.exp(3))), 'paired mean NLL'),
            ('m', lambda t,c: c['chunks'][1].update(method='paired'), 'Mini exactness'),
    ):
        altered = deepcopy(samples[tag])
        mutate(*altered)
        reject(lambda: p.verify_pair(tag, *altered), why)


class Triad(unittest.TestCase):
    def test_complete_and_rejections(self):
        exercise()

    def test_pair_binding(self):
        with TemporaryDirectory() as tmp:
            item = ["l"]
            for name, doc in zip(("summary","chart"),fixture("l"),strict=True):
                path = Path(tmp)/name
                raw = p.canon(doc).encode()
                path.write_bytes(raw)
                item.extend([path,hashlib.sha256(raw).hexdigest()])
            result = p.review([item])
            self.assertEqual(result["missing_models"],["m","t"])
            self.assertFalse(result["raw_positions_rechecked"])
            with self.assertRaises(ValueError):
                p.review([item,item])
            with self.assertRaises(ValueError):
                p.review([[*item[:-1],"a"*64]])

    def test_coordinates(self):
        t,c = fixture("l")
        c["extremes"]["native"]["kl"][0]["target_nll_delta"] = 0.
        with self.assertRaisesRegex(ValueError,"conflicting"):
            p.verify_pair("l",t,c)

    def test_llama_outer(self):
        report,chart = fixture("l")
        roles = {name:dict(chunks=655,windows=56,process_elapsed_s=2.,process_cpu_s=1.,
                           pd0_launches=value["launches"],peak_mib=value["peak_mib"])
                 for name,value in report["coverage"].items()}
        doc = dict(roles=roles,model=report["model_sha256"],geometry=report["protocol"],
                   fresh_receipts=168,chunks=655,targets=167025,deploy=False,manifest=report["manifest"])
        with TemporaryDirectory() as tmp:
            def seal(name,data):
                path = Path(tmp)/name
                raw = p.canon(data).encode()
                path.write_bytes(raw)
                return [path,hashlib.sha256(raw).hexdigest()]
            pair = ["l",*seal("summary",report),*seal("positions",chart)]
            outer=seal("outer",doc)
            result = p.review([pair],outer=outer)
            with self.assertRaisesRegex(ValueError,"closed outer"):
                p.project(p.review([pair]))
            summary=p.project(result)
            item=summary["models"]["l"]
            self.assertEqual(item["logical_projections"],146720)
            self.assertNotIn("exact_extreme_coordinates",item)
            self.assertNotIn("loader",item)
            self.assertEqual(item["pins"]["outer"],outer[1])
            for mutate in (lambda x:x.update(targets=373*255),lambda x:x.update(route="56d"),
                           lambda x:x.update(loader={}),lambda x:x["pins"].pop("outer"),
                           lambda x:x["outer"].update(fresh_receipts=167),
                           lambda x:x["native"].update(mean_kl=-1),
                           lambda x:x["stock"].update(top1_rate=0),
                           lambda x:x["cpu"].update(ppl=0),
                           lambda x:x["native"].update(rmse=1.0),
                           lambda x:x["top1_four_way"].update(both=True)):
                bad=deepcopy(summary)
                mutate(bad["models"]["l"])
                with self.assertRaises(ValueError):
                    p.check_public(bad)
            from test_entry import Entry
            invoke=Entry().invoke
            args=["triad","--pair",*pair,"--llama-outer",*outer]
            dest=Path(tmp)/"summary-public"
            _,saved=invoke(*args,"--public-out",dest)
            proof=["--published",dest,saved["sha256"]]
            self.assertFalse(invoke("triad",*proof)[1]["source_documents_rechecked"])
            self.assertTrue(invoke(*args,*proof)[1]["source_documents_rechecked"])
            with self.assertRaises(FileExistsError):
                invoke(*args,"--public-out",dest)
            with self.assertRaises(ValueError):
                invoke("triad","--published",dest,"1"*64)
            changed=deepcopy(summary)
            changed["models"]["l"]["pins"]["outer"]="2"*64
            with self.assertRaisesRegex(ValueError,"projection differs"):
                invoke(*args,"--published",*seal("changed",changed))
            self.assertEqual(result["models"]["l"]["outer"]["fresh_receipts"],168)
        for mutate in (lambda x:x.update(chunks=373),lambda x:x.update(fresh_receipts=167),
                       lambda x:x.update(manifest="0"*64),lambda x:x["roles"].pop("stock"),
                       lambda x:x["roles"]["cpu"].update(pd0_launches=1),
                       lambda x:x["roles"]["stock"].update(peak_mib=0),
                       lambda x:x["roles"]["native"].update(windows=55)):
            item = deepcopy(doc)
            mutate(item)
            with self.assertRaises(ValueError):
                p.llama_outer(report,item)

    def test_public_legacy(self):
        with TemporaryDirectory() as tmp:
            pairs=[]
            for tag in ("m","t"):
                item=[tag]
                for i,doc in enumerate(fixture(tag)):
                    path=Path(tmp)/(tag+str(i))
                    raw=p.canon(doc).encode()
                    path.write_bytes(raw)
                    item.extend([path,hashlib.sha256(raw).hexdigest()])
                pairs.append(item)
            published=p.project(p.review(pairs))
            self.assertEqual(set(published["models"]),{"m","t"})
            tiny=published["models"]["t"]
            self.assertEqual(tiny["stock"],tiny["native"])
            self.assertLess(tiny["stock_native_identical_chunks"],tiny["complete_chunks"])
            published["models"]["m"]["proof_methods"]={"fresh":559}
            with self.assertRaisesRegex(ValueError,"proof methods"):
                p.check_public(published)
