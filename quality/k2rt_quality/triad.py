# SPDX-License-Identifier: Apache-2.0
"""Replay sealed CPU, repaired community and native WikiText-2 summary pairs."""
import math
from pathlib import Path

from .contracts import MODELS, MINI
from .integrity import require as need, digest as pin, document, canon
from .precision import integer, number, bound, close, exact_fields, STARTS, width, VOCAB

HERE = Path(__file__).resolve().parent
CORPUS, PROTOCOL = MINI["corpus"], MINI["protocol"]
MODEL, SEQUENCE, TOKENS = MINI["q4"], MINI["sequence"], MODELS["m"][3]
BLOCKS = TOKENS//512
COUNT = BLOCKS*255
IDENTITY = dict(model_sha256=MODEL, corpus_sha256=CORPUS, sequence_sha256=SEQUENCE, protocol=PROTOCOL)
GEOMETRY = dict(tokens=TOKENS, vocab=VOCAB, ctx=512, add_bos=0, chunks=BLOCKS, targets=COUNT, unscored_tail=375)
ROW_FIELDS = 'first_chunk chunks cpu_nll_sum device_nll_sum kl_cpu_device_sum top1_agree logit_linf squared_error_sum'.split()
HISTORY_SHA = 'fb91e6fb832a312061cdd42aeecba79d9b873cee22ec997760969202056d007e'


ROLES = ('stock', 'native')
TOP1 = ('both', 'stock_only', 'native_only', 'neither')
ENVELOPES = ('abs_log_ppl_envelope', 'mean_kl_envelope')
LOCAL = ('delta_log_ppl', 'mean_kl', 'kl_max', 'max_abs', 'nll_abs_max', 'rmse', *ENVELOPES)
STATS = ('mean_nll', 'ppl', 'delta_log_ppl', 'mean_kl', 'top1_agree', 'top1_rate', 'max_abs', 'rmse')
EXTREMA = {'kl': 'kl_max', 'logit_linf': 'max_abs', 'absolute_target_nll_delta': 'nll_abs_max'}



def history():
    return document(HERE/"mini-history.json", HISTORY_SHA)


def validate(history):
    expected = dict(schema='wiki55-mini-compact-v1', complete=True, **IDENTITY, **GEOMETRY,
                    same_stock_k2rt_score_bytes=True, columns=ROW_FIELDS)
    need(type(history) is dict and history.keys() == {*expected, 'rows'}, 'invalid compact archive fields')
    need(all(type(history[key]) is type(value) and history[key] == value for key, value in expected.items()),
         'compact archive identity or scope differs')
    rows = history['rows']
    need(type(rows) is list and len(rows) == len(STARTS), 'incomplete or duplicate shard inventory')
    for first, row in zip(STARTS, rows, strict=True):
        need(type(row) is list and len(row) == len(ROW_FIELDS), 'invalid shard columns')
        start, n, cpu, dev, kl, top1, maximum, sq = row
        integer(start, first, first)
        integer(n, width(first), width(first))
        for value in (cpu, dev, kl, maximum, sq):
            number(value)
        integer(top1, 0, 255*n)
        low, high = maximum**2, 255*n*VOCAB*maximum**2
        need(low*(1-1e-13) <= sq <= high*(1+1e-13), 'inconsistent squared error extent')
        need(abs(cpu-dev) <= 255*n*2*maximum + 1e-9 and kl <= 255*n*2*maximum + 1e-9,
             'NLL or KL outside logit perturbation bound')
        if maximum == 0:
            need(cpu == dev and kl == 0 and top1 == 255*n, 'identical CPU and device logits have changed statistics')
    need(sum(row[1] for row in rows) == BLOCKS, 'wrong full coverage')
    return rows


def replay(history):
    rows = validate(history)
    cpu_nll, device_nll, kl = (math.fsum(row[i] for row in rows) for i in (2, 3, 4))
    top1 = sum(row[5] for row in rows)
    reference = dict(nll_sum=cpu_nll, mean_nll=cpu_nll/COUNT, ppl=math.exp(cpu_nll/COUNT))
    device = dict(nll_sum=device_nll, mean_nll=device_nll/COUNT, ppl=math.exp(device_nll/COUNT),
                  delta_log_ppl=device_nll/COUNT-reference['mean_nll'], mean_kl=kl/COUNT,
                  top1_agree=top1, top1_rate=top1/COUNT, max_abs=max(row[6] for row in rows),
                  rmse=math.sqrt(math.fsum(row[7] for row in rows)/(COUNT*VOCAB)))
    return dict(schema='wiki55-mini-replay-v1', complete=True, **IDENTITY, **GEOMETRY,
                stock_k2rt_identical_targets=COUNT, cpu=reference, stock=device, k2rt=dict(device))


def compare_panels(panels, role, expected, label):
    count = 255*len(panels)
    stats = [row[role] for row in panels]
    shares = f'{role}_only'
    top1 = sum(row['top1']['both'] + row['top1'][shares] for row in panels)
    need(top1 == integer(expected['top1_agree'], 0, count), f'{label} Top1 differs')
    close(math.fsum(number(x['delta_log_ppl'], False) for x in stats)/len(panels), expected['delta_log_ppl'], label+' delta log PPL')
    close(math.fsum(number(x['mean_kl']) for x in stats)/len(panels), expected['mean_kl'], label+' mean KL')
    close(max(number(x['max_abs']) for x in stats), expected['max_abs'], label+' maximum error')
    close(math.sqrt(math.fsum(number(x['rmse'])**2 for x in stats)/len(panels)), expected['rmse'], label+' logit RMSE')
    return top1


def historical_check(triad, panels):
    source = history()
    prev = replay(source)
    for role in ("cpu", "stock"):
        for key, value in triad[role].items():
            close(value, prev[role][key], "historical "+role+" "+key)
    for first, n, cpu, device, kl, top1, maximum, sq in source["rows"]:
        size = n*255
        compare_panels(panels[first:first+n], "stock", dict(
            top1_agree=top1, delta_log_ppl=(device-cpu)/size, mean_kl=kl/size,
            max_abs=maximum, rmse=math.sqrt(sq/(size*VOCAB))), "per-shard historical stock")


def validate_coverage(triad, tag, methods, blocks, layers, route):
    roles = {'cpu', 'native'} if tag == 'm' else {'cpu', 'stock', 'native'}
    exact_fields(triad['coverage'], roles, 'route coverage')
    exact_fields(triad['loader'], roles, 'loader identity')
    for value in triad['loader'].values():
        pin(value)
    need(triad['loader']['native'] not in {triad['loader'][r] for r in roles-{'native'}},
         'native reused a reference loader')
    for name in ('contract', 'manifest', 'evidence'):
        pin(triad[name])
    c = triad['coverage']
    if tag == 'm' and not methods.get('paired'):
        exact_fields(c['cpu'], (), 'unused historical CPU replay')
    else:
        exact_fields(c['cpu'], ('launches', 'peak_mib'), 'CPU replay coverage')
        integer(c['cpu']['launches'], 0, 0)
        need(number(c['cpu']['peak_mib']) == 0, 'CPU recorded device memory')
    if 'stock' in c:
        exact_fields(c['stock'], ('launches', 'peak_mib'), 'stock coverage')
        integer(c['stock']['launches'], 1, 2**63-1)
        bound(number(c['stock']['peak_mib']), 7750, 'stock peak')
    n = c['native']
    exact_fields(n, ('calls', 'dense', 'prepared', 'graphs', 'weights', 'roots', 'peak_scratch', 'captures', 'launches', 'peak_mib'),
                 'native coverage')
    for key in n.keys()-{'peak_mib'}:
        integer(n[key], 0, 2**63-1)
    need(n['calls'] == n['dense']+n['prepared'] == 7*layers*blocks and n['graphs'] >= blocks and n['launches'] > 0,
         'native logical projection coverage differs')
    bound(number(n['peak_mib']), 7750, 'native peak')
    if route == '56b':
        need(not any(n[key] for key in ('weights', 'roots', 'peak_scratch', 'captures')), '56b has foreign ownership or group coverage')
    else:
        need(n['weights'] > 0 and n['roots'] > 0 and n['captures'] > 0 and
             0 < n['peak_scratch'] <= (64 if tag == 'm' else 80)*(1 << 20), '56d ownership, capture or scratch differs')


def panel_check(panel, index, role):
    v = panel[role]
    exact_fields(v, LOCAL, 'per-chunk metrics')
    for key in LOCAL:
        number(v[key], key != 'delta_log_ppl')
    bound(abs(v['delta_log_ppl']), v['abs_log_ppl_envelope'], f'chunk {index} |delta log PPL|')
    bound(v['mean_kl'], v['mean_kl_envelope'], f'chunk {index} mean KL')
    bound(v['mean_kl'], v['kl_max'], f'chunk {index} maximum KL')
    bound(v['abs_log_ppl_envelope'], 2*v['max_abs'], f'chunk {index} NLL envelope')
    bound(v['mean_kl_envelope'], min(2*v['max_abs'], .5*v['max_abs']**2), f'chunk {index} KL envelope')
    bound(abs(v['delta_log_ppl']), v['nll_abs_max'], f'chunk {index} maximum target NLL')
    bound(v['nll_abs_max'], 2*v['max_abs'], f'chunk {index} target NLL')
    bound(v['kl_max'], min(2*v['max_abs'], .5*v['max_abs']**2), f'chunk {index} forward KL')
    bound(v['rmse'], v['max_abs'], f'chunk {index} logit RMSE')


def extremes_check(chart, panels, role):
    extreme = chart['extremes'][role]
    exact_fields(extreme, EXTREMA, 'extreme statistics')
    deltas = {}
    for metric, key in EXTREMA.items():
        rows = extreme[metric]
        need(type(rows) is list and len(rows) == 8, 'fixed local extreme inventory differs')
        previous = None
        positions = set()
        represented = set()
        for row in rows:
            exact_fields(row, ('value', 'target_position', 'chunk', 'position', 'target_nll_delta'), 'extreme position')
            chunk = integer(row['chunk'], 0, len(panels)-1)
            pos = integer(row['position'], 256, 510)
            target = integer(row['target_position'], 512*chunk+pos+1, 512*chunk+pos+1)
            value, delta = number(row['value']), number(row['target_nll_delta'], False)
            pair = (value, -target)
            need(target not in positions and (previous is None or pair <= previous), 'duplicate or unsorted extreme position')
            positions.add(target)
            previous = pair
            bound(value, panels[chunk][role][key], 'extreme row')
            if chunk not in represented:
                close(value, panels[chunk][role][key], "first extreme of chunk")
                represented.add(chunk)
            need(deltas.setdefault(target, delta) == delta, "conflicting target NLL delta")
            bound(abs(delta), panels[chunk][role]['nll_abs_max'], 'extreme target delta')
            if metric == 'absolute_target_nll_delta':
                close(value, abs(delta), 'extreme target delta magnitude')
        close(rows[0]['value'], max(row[role][key] for row in panels), 'maximum local error')
        for index, panel in enumerate(panels):
            if index not in represented:
                bound(panel[role][key], rows[-1]['value'], "omitted larger extreme")


def verify_pair(tag, triad, chart):
    need(tag in MODELS, 'unknown model label')
    name, model, seq, tokens, vocab, bos, layers, route = MODELS[tag]
    blocks, tail = divmod(tokens, 512)
    targets = 255*blocks
    scope = dict(schema='wiki57-live-summary-v1', complete=True, model_sha256=model, sequence_sha256=seq,
                 corpus_sha256=CORPUS, protocol=PROTOCOL, tokens=tokens, chunks=blocks,
                 targets=targets, unscored_tail=tail)
    keys = {*scope, 'cpu', *ROLES, 'methods', 'stock_native_identical_chunks'}
    exact_fields(triad, {*keys, 'contract', 'manifest', 'evidence', 'deploy', 'loader', 'route', 'coverage'}, 'triad receipt')
    exact_fields(chart, ('schema', 'cohort', 'chunks', 'top1', 'stock_native_top1_disagreements', 'extremes', 'mean_envelopes'), 'position chart')
    need(triad['deploy'] is False and triad['route'] == route and chart['schema'] == 'wiki57-position-chart-v1',
         'wrong research scope, native route or chart schema')
    need(all(type(triad[k]) is type(v) and triad[k] == v for k, v in scope.items()), 'model, tokenizer, corpus or geometry differs')
    exact_fields(chart['cohort'], keys, 'chart cohort')
    need(canon(chart['cohort']) == canon({k:triad[k] for k in keys}),
         'chart is not from the sealed triad')
    exact_fields(triad['cpu'], ('mean_nll', 'ppl'), 'CPU absolute stats')
    close(triad['cpu']['ppl'], math.exp(number(triad['cpu']['mean_nll'])), 'CPU PPL from NLL')
    panels = chart['chunks']
    need(type(panels) is list and len(panels) == blocks, 'partial, duplicate or extra chunks')
    counts = dict.fromkeys(TOP1, 0)
    totals = [0, 0]
    methods, exact_chunks = {}, 0
    for index, panel in enumerate(panels):
        exact_fields(panel, ('chunk', 'targets', 'first_target', 'method', 'stock_native_exact', 'top1',
                             'stock_native_top1_disagreements', *ROLES), 'chunk receipt')
        integer(panel['chunk'], index, index)
        integer(panel['targets'], 255, 255)
        integer(panel['first_target'], 512*index+257, 512*index+257)
        method, exact = panel['method'], panel['stock_native_exact']
        need(type(exact) is bool and method in (('reuse-stock', 'paired') if tag == 'm' else ('fresh',)), 'wrong historical/fresh proof method')
        if index == 0 or (index-1) % 12 == 0:
            hold = method, exact
        need((method, exact) == hold, 'mixed proof or exactness within one shard')
        need(tag != 'm' or exact is (method == 'reuse-stock'), 'Mini exactness and replay method differ')
        methods[method] = methods.get(method, 0)+1
        exact_chunks += int(exact)
        pairs = panel['top1']
        exact_fields(pairs, TOP1, 'Top1 four-way counts')
        need(sum(integer(pairs[k], 0, 255) for k in TOP1) == 255, 'wrong Top1 count for chunk')
        for k in TOP1:
            counts[k] += pairs[k]
        lower = pairs['stock_only']+pairs['native_only']
        bounds = [0, 0] if exact else [lower, lower+pairs['neither']]
        if exact:
            need(lower == 0 and panel['stock'] == panel['native'], 'exact FP32 claim has unequal statistics')
        need(canon(panel['stock_native_top1_disagreements']) == canon(bounds), 'wrong cross-backend Top1 range')
        totals = [a+b for a, b in zip(totals, bounds)]
        for role in ROLES:
            panel_check(panel, index, role)
    exact_fields(triad['methods'], methods, 'proof method counts')
    for method, count in methods.items():
        integer(triad['methods'][method], count, count)
    integer(triad['stock_native_identical_chunks'], exact_chunks, exact_chunks)
    need(canon(chart['top1']) == canon(counts) and canon(chart['stock_native_top1_disagreements']) == canon(totals), 'wrong aggregate Top1 evidence')
    validate_coverage(triad, tag, methods, blocks, layers, route)
    exact_fields(chart['extremes'], ROLES, 'extreme arms')
    exact_fields(chart['mean_envelopes'], ROLES, 'envelope arms')
    public = {'cpu': {key: triad['cpu'][key] for key in ('mean_nll', 'ppl')}}
    for role in ROLES:
        stats = triad[role]
        exact_fields(stats, STATS, 'aggregate arm metrics')
        for field in set(STATS)-{'top1_agree'}:
            number(stats[field], field != 'delta_log_ppl')
        agreed = compare_panels(panels, role, stats, role)
        close(stats['top1_rate'], agreed/targets, 'global Top1 rate')
        close(stats['mean_nll'], triad['cpu']['mean_nll']+stats['delta_log_ppl'], 'paired mean NLL')
        close(stats['ppl'], math.exp(stats['mean_nll']), 'paired PPL from NLL')
        extreme = chart['mean_envelopes'][role]
        exact_fields(extreme, ENVELOPES, 'full corpus envelope')
        for key in ENVELOPES:
            close(extreme[key], math.fsum(row[role][key] for row in panels)/blocks, role+' '+key)
        extremes_check(chart, panels, role)
        public[role] = {key: stats[key] for key in STATS}
        public[role].update({key: chart['extremes'][role][key][0]['value'] for key in EXTREMA})
        public[role]['error_envelopes'] = {key: extreme[key] for key in ENVELOPES}
    if tag == 'm':
        historical_check(triad, panels)
    return dict(model=name, model_sha256=model, sequence_sha256=seq, token_count=tokens, vocab=vocab, add_bos=bos,
                complete_chunks=blocks, targets=targets, unscored_tail_tokens=tail, proof_methods=methods,
                source={'cpu': 'historical paired reference, replay on changed native shards' if tag == 'm' else 'fresh',
                        'stock': 'historical repaired community' if tag == 'm' else 'fresh repaired community', 'native': 'fresh'},
                arms=public, stock_native=dict(paired_statistics_equal=triad['stock'] == triad['native'],
                    fp32_identical_chunks=exact_chunks, fp32_identical_targets=255*exact_chunks,
                    full_fp32_score_bytes_equal=exact_chunks == blocks, top1_disagreements_bounds=totals),
                reported_ppl_equal={f'{a}_{b}': triad[a]['ppl'] == triad[b]['ppl']
                                    for a, b in (('cpu', 'stock'), ('cpu', 'native'), ('stock', 'native'))},
                cpu_device_fp32_exactness='unreported', top1_four_way=counts)


def position(row):
    chunk=row['chunk']
    start=0 if chunk==0 else 1+12*((chunk-1)//12)
    return dict(chunk=chunk, logit_position=row['position'], target_position=row['position']+1,
                global_target_position=row['target_position'], shard_first_chunk=start,
                shard_local_score_row=(chunk-start)*255+row['position']-256,
                value=row['value'], signed_nll_delta=row['target_nll_delta'])


def model_report(tag, triad, chart):
    frozen=verify_pair(tag,triad,chart)
    n=frozen['targets']
    arms={}
    for role in ROLES:
        data=frozen['arms'][role]
        arms[role]=dict(data,top1_agreed_targets=data['top1_agree'],top1_compared_targets=n,
                        top1_disagreed_targets=n-data['top1_agree'],
                        kl_sum_implied_by_closed_mean=data['mean_kl']*n,
                        nll_sum_implied_by_closed_mean=data['mean_nll']*n)
    exact = frozen["stock_native"]["full_fp32_score_bytes_equal"]
    if exact:
        need(chart["extremes"]["stock"] == chart["extremes"]["native"],
             "identical devices have different global extrema")
    return dict(model=frozen["model"], model_sha256=frozen["model_sha256"],
                sequence_sha256=frozen["sequence_sha256"], vocab=frozen["vocab"],
                add_bos=frozen["add_bos"], proof_methods=frozen["proof_methods"],
                route=triad["route"], targets=n, complete_chunks=frozen["complete_chunks"],
                unscored_tail_tokens=frozen["unscored_tail_tokens"],
                cpu_device_fp32_exactness=frozen["cpu_device_fp32_exactness"],
                same_gguf_protocol=dict(cpu=frozen["arms"]["cpu"],arms=arms,source=frozen["source"],
                                        observed_stock_native=frozen["stock_native"],
                                        top1_four_way=frozen["top1_four_way"]),
                exact_extreme_coordinates={r:{metric:[position(x) for x in items]
                                            for metric,items in chart["extremes"][r].items()} for r in ROLES})


def llama_outer(triad,outer):
    """Link a closed process aggregate to the already verified Llama 2 triad."""
    blocks = MODELS["l"][3]//512
    windows = 1+len(range(1,blocks,12))
    roles = ("cpu","stock","native")
    expected = dict(geometry=PROTOCOL,model=MODELS["l"][1],manifest=triad["manifest"],
                    fresh_receipts=len(roles)*windows,chunks=blocks,targets=255*blocks,deploy=False)
    exact_fields(outer,(*expected,"roles"),"outer receipt")
    need(canon({k:outer[k] for k in expected})==canon(expected),"Llama outer binding")
    exact_fields(outer["roles"],roles,"Llama process roles")
    for role in roles:
        coverage = triad["coverage"][role]
        item = outer["roles"][role]
        exact_fields(item,("chunks","windows","process_elapsed_s","process_cpu_s",
                           "pd0_launches","peak_mib"),"process counters")
        integer(item["chunks"],blocks,blocks)
        integer(item["windows"],windows,windows)
        integer(item["pd0_launches"],coverage["launches"],coverage["launches"])
        need(number(item["peak_mib"])==coverage["peak_mib"],"peak disagrees with coverage")
        need(number(item["process_elapsed_s"])>0,"empty process duration")
        number(item["process_cpu_s"])
    return dict(windows_per_role=windows,fresh_receipts=outer["fresh_receipts"],
                process_aggregates_checked=True,individual_receipts_rechecked=False)


def review(inputs,*,outer=None):
    pairs, pins = {}, {}
    for tag, summary, key, chart, chart_key in inputs:
        need(tag in MODELS and tag not in pairs, "unknown or repeated cohort")
        pairs[tag] = (document(Path(summary), key), document(Path(chart), chart_key))
        pins[tag] = dict(triad=key, positions=chart_key)
    need(pairs, "no sealed pairs")
    for k in ("contract","manifest","evidence"):
        need(len({v[0][k] for v in pairs.values()}) == len(pairs), "reused " + k)
    results = {tag:model_report(tag,*pair) for tag,pair in pairs.items()}
    if outer is not None:
        need("l" in pairs,"missing Llama triad")
        path,key = outer
        results["l"]["outer"] = llama_outer(pairs["l"][0],document(Path(path),key))
        pins["l"]["outer"] = key
    return dict(models=results, protocol=PROTOCOL, corpus_sha256=CORPUS,
                pins=pins, missing_models=sorted(set(MODELS)-set(pairs)),
                all_models_complete=set(pairs)==set(MODELS),
                metric_directions=dict(kl="cpu_to_arm", top1="cpu_vs_arm"),
                raw_positions_rechecked=False, raw_scores_rechecked=False, deploy=False)


# Public projections are per completed model. No coordinates or execution metadata.
def public_scope(tag):
    name,model,seq,tokens,vocab,bos,layers,route = MODELS[tag]
    blocks,tail = divmod(tokens,512)
    scope = dict(model=name,model_sha256=model,sequence_sha256=seq,vocab=vocab,add_bos=bos,
                 tokens=tokens,complete_chunks=blocks,targets=255*blocks,unscored_tail_tokens=tail,
                 route=route,logical_projections=7*layers*blocks,cpu_device_fp32_exactness="unreported")
    if tag=="l":
        windows=1+len(range(1,blocks,12))
        scope["outer"]=dict(windows_per_role=windows,fresh_receipts=3*windows,
                            process_aggregates_checked=True,individual_receipts_rechecked=False)
    return scope


PUBLIC_SCOPE = dict(schema="wiki.triad.summary.v1",corpus="WikiText-2 raw test",corpus_sha256=CORPUS,
                    protocol=PROTOCOL,scored_logits=[256,510],targets_per_block=255,
                    metric_directions=dict(kl="cpu_to_arm",top1="cpu_vs_arm"),
                    raw_positions_rechecked=False,raw_scores_rechecked=False,deploy=False)


def project(report):
    models={}
    for tag,item in report["models"].items():
        scope=public_scope(tag)
        if tag=="l":
            need(item.get("outer")==scope["outer"],"Llama publication requires closed outer receipt")
        stats=item["same_gguf_protocol"]
        arms={role:{k:stats["arms"][role][k] for k in STATS} for role in ROLES}
        models[tag]=dict(**scope,pins=report["pins"][tag],proof_methods=item["proof_methods"],
                         cpu=stats["cpu"],**arms,top1_four_way=stats["top1_four_way"],
                         stock_native_identical_chunks=stats["observed_stock_native"]["fp32_identical_chunks"])
    return check_public(dict(**PUBLIC_SCOPE,models=models))


def check_public(data):
    """Validate externally pinned aggregates. Only the original pair proves the block inventory."""
    exact_fields(data,(*PUBLIC_SCOPE,"models"),"public summary")
    need(canon({k:data[k] for k in PUBLIC_SCOPE})==canon(PUBLIC_SCOPE),"public scope")
    models=data["models"]
    need(type(models) is dict and models and models.keys()<=MODELS.keys(),"model set")
    seen=set()
    for tag,item in models.items():
        scope=public_scope(tag)
        exact_fields(item,(*scope,"pins","proof_methods","cpu",*ROLES,"top1_four_way",
                           "stock_native_identical_chunks"),"public model")
        need(canon({k:item[k] for k in scope})==canon(scope),"model coverage")
        exact_fields(item["pins"],("triad","positions","outer") if tag=="l" else
                     ("triad","positions"),"sealed inputs")
        for key in item["pins"].values():
            pin(key)
            need(key not in seen,"reused document pin")
            seen.add(key)
        blocks,n=scope["complete_chunks"],scope["targets"]
        exact=integer(item["stock_native_identical_chunks"],0,blocks)
        methods={"fresh":blocks} if tag!="m" else {
            k:v for k,v in (("reuse-stock",exact),("paired",blocks-exact)) if v}
        need(canon(item["proof_methods"])==canon(methods),"proof methods")
        cpu=item["cpu"]
        exact_fields(cpu,("mean_nll","ppl"),"public CPU")
        close(cpu["ppl"],math.exp(number(cpu["mean_nll"])),"CPU PPL")
        counts=item["top1_four_way"]
        exact_fields(counts,TOP1,"public Top1")
        need(sum(integer(v,0,n) for v in counts.values())==n,"Top1 denominator")
        need(counts["stock_only"]+counts["native_only"]<=(blocks-exact)*255,"Top1 exactness")
        for role in ROLES:
            arm=item[role]
            exact_fields(arm,STATS,"public device")
            for k in STATS:
                number(arm[k],k!="delta_log_ppl")
            agreed=integer(arm["top1_agree"],0,n)
            need(agreed==counts["both"]+counts[role+"_only"],"Top1 counts")
            close(arm["top1_rate"],agreed/n,"Top1 rate")
            close(arm["mean_nll"],cpu["mean_nll"]+arm["delta_log_ppl"],"paired NLL")
            close(arm["ppl"],math.exp(arm["mean_nll"]),"device PPL")
            lim=arm["max_abs"]
            bound(arm["rmse"],lim,"RMSE")
            bound(arm["mean_kl"],min(2*lim,.5*lim**2),"KL")
            bound(abs(arm["delta_log_ppl"]),2*lim,"loss shift")
        need(exact!=blocks or item["stock"]==item["native"],"unequal exact arms")
    return data
