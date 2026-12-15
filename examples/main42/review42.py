"""Summarize a local41 suite. Read only completed runs, never infer kernel clocks."""
from pathlib import Path
import hashlib
import json
import re
import statistics
import sys


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def summarize(root):
    run = root / 'run'
    closed = read(run / 'closed.json')['retired']
    check(len(closed) == 2 and all(not r['signal_kill'] and r['exit_code'] == 0 for r in closed), 'process retirement')
    metrics = read(run / 'measurements.json')
    if metrics.get('schema') == 'k2rt.main42.combined.v1':
        metrics=dict(metrics)
        metrics['cases'] = {}
        res=[]
        for sub in metrics['suites']:
            part=run / 'suites' / sub
            if not (part/'measurements.json').is_file():
                continue
            for key,val in read(part/'measurements.json')['cases'].items():
                if 'sampled_tokens' in val:
                    metrics['cases'][sub+'/'+key]=val
            res += rows(part/'resources.jsonl')
    else:
        res = rows(run / 'resources.jsonl')
    check(all('error' not in x for x in res), 'resource monitor')
    engine = [x['processes']['engine'] for x in res]
    summary = dict(metrics)
    summary['observed_engine'] = {k: max(x[k] for x in engine) for k in
        ('VmRSS_bytes', 'VmHWM_bytes', 'RssAnon_bytes', 'VmSwap_bytes', 'majflt')}
    summary['observed_engine']['max_io_bytes'] = {k: max(x['io_bytes'][k] for x in engine)
                                                   for k in ('read_bytes', 'write_bytes')}
    summary['observed_frontend_rss'] = max(x['processes']['strata']['VmRSS_bytes'] for x in res)
    stat = read(root / 'ok.json')
    summary['system_delta'] = {k: stat['end'][k] - stat['start'][k] for k in ('pswpin', 'pswpout', 'pgmajfault')}
    log = (run / 'service/llama-server.log').read_text(encoding='utf8', errors='replace')
    cpu = [int(x) for x in re.findall(r' routed_cpu_rows=(\d+) ', log)]
    summary['cpu_route_rows'] = sum(cpu) if cpu else None
    summary['graphs'] = len(cpu) if cpu else None
    resources = [run/'resources.jsonl']
    if metrics.get('schema') == 'k2rt.main42.combined.v1':
        resources = [run/'suites'/s/'resources.jsonl' for s in metrics['suites']
                     if (run/'suites'/s/'measurements.json').is_file()]
    summary['sha256'] = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                         [run/'measurements.json', run/'service/llama-server.log', *resources,
                          root/'samples.jsonl', root/'ok.json', root/'task.json']}
    if metrics['arm'] == 'cpu':
        check('K41 layer=' not in log and 'K2RT41 event=' not in log, 'cpu route')
        return summary
    stat_rows = rows(root / 'samples.jsonl')
    summary['hbm_sample_peak'] = [max(d['hbm_pages'] * d['page_bytes'] for d in
                                      (row['domains'][i] for row in stat_rows)) for i in range(2)]
    calls = re.findall(r'K41 layer=(\d+) pd=(\d+) status=0 launches=\d+ waits=([14]) ns=(\d+) copy_ns=(\d+) '
                       r'validation_ns=(\d+) stages=(\d+),(\d+),(\d+),(\d+) h2d=(\d+) d2h=(\d+)', log)
    check(len(calls) > 0 and len(calls) == log.count('K41 layer=') == log.count('K2RT41 event=top8 '), 'calls')
    actual = [int(n) for n in re.findall(r'K41 layer=\d+ pd=\d+ status=0 launches=(\d+) ', log)]
    hits = re.findall(r'^K42 wsd layer=(\d+) pd=([01]) hits=([0-8])$', log, re.M)
    check(len(actual) == len(calls) and len(hits) == log.count('K42 wsd '), 'count records')
    counts = [0, 0]
    seen = set()
    if hits:
        check(len(hits) == len(calls), 'cache events')
        summary['wsd_hits'] = sum(int(q[2]) for q in hits)
    for i, (call, n) in enumerate(zip(calls, actual)):
        layer, pd = call[:2]
        if hits:
            l, p, h = hits[i]
            check((layer, pd) == (l, p) and (l in seen or h == '0'), 'cache key or cold miss')
            check(n == 52 - 2 * int(h) and call[2] == '4', 'cache launch count')
        else:
            check(n == 52, 'original launch count')
        counts[int(pd)] += n
        seen.add(layer)
    names = 'wall copy validation encode projection_swiglu encode_down down_combine'.split()
    layers = {}
    for layer in sorted({int(c[0]) for c in calls}):
        items = [tuple(map(int, c[3:])) for c in calls if int(c[0]) == layer]
        check(all(int(c[1]) == int(layer >= 22) for c in calls if int(c[0]) == layer), 'placement')
        layers[layer] = dict(rows=len(items), median_ns={name:statistics.median(x[i] for x in items)
                            for i, name in enumerate(names)}, sum_ns={name:sum(x[i] for x in items)
                            for i, name in enumerate(names)})
    for layer in (3, 28, 37):
        if layer in layers:
            for section in ('median_ns', 'sum_ns'):
                data = layers[layer][section]
                for name in names[2:]:
                    del data[name]  # four phase times are unavailable on the single-wait path
    summary['layers'] = layers
    check(sorted(layers) == read(root/'task.json')['layers'], 'layer set')
    summary['sum_of_layer_medians_ms'] = {name:sum(row['median_ns'][name] for row in layers.values()) / 1e6
                                           for name in names if all(name in row['median_ns'] for row in layers.values())}
    summary['resident_ns'] = int(re.search(r'K41 resident_ns=(\d+)', log)[1])
    ready = re.search(r'K41 ready allocations=(\d+) bindings=(\d+) h2d_pd0=(\d+) h2d_pd1=(\d+) d2h=(\d+)', log)
    end = re.search(r'K41 before_close report_rc=0 attempts=(\d+) h2d=(\d+) d2h=(\d+) pending=0 ambiguous=0', log)
    summary['startup_h2d'] = [int(ready[3]), int(ready[4])]
    summary['hot_h2d'] = sum(int(c[-2]) for c in calls)
    summary['hot_d2h'] = sum(int(c[-1]) for c in calls)
    check(int(end[1]) == sum(counts) and int(end[2]) == sum(summary['startup_h2d']) + summary['hot_h2d']
          and int(end[3]) == int(ready[5]) + summary['hot_d2h'], 'transfers')
    summary['submissions'] = int(end[1])
    summary['waits'] = sum(int(c[2]) for c in calls)
    check(all(int(r[2]) == (1 if int(r[0]) in (3, 28, 37) else 4) for r in calls), 'wait contract')
    totals = re.findall(r'K41 closed=1 rc=0 pd0=(\d+) pd1=(\d+) launches=(\d+) waits=(\d+)', log)
    check(len(totals)==1 and list(map(int, totals[0])) == [
        sum(r[1]=='0' for r in calls), sum(r[1]=='1' for r in calls),
        summary['submissions'], summary['waits']], 'retired owner')
    summary['top8_rows'] = len(calls)
    summary['queues'] = read(root / 'delta.json')
    check([sum(q) for q in summary['queues']] ==
          counts, 'PD counts')
    check(len(summary['queues']) == 2 and all(len(x) == 8 and min(x) >= 0 for x in summary['queues']), 'queue count')
    cases = list(metrics['cases'].values())
    if len(cases) and all('sampled_tokens' in x for x in cases):
        decode = sum(x['decode_ms'] for x in cases)
        requests = sum(x['wall_ms'] for x in cases)
        pp = sum(x['prefill_ms'] for x in cases)
        summary['rates'] = dict(
            decode=sum(x['tpot_intervals'] for x in cases) * 1000 / decode if decode else None,
            request=sum(x['sampled_tokens'] for x in cases) * 1000 / requests,
            prefill=sum(x['computed_prompt_tokens'] for x in cases) * 1000 / pp if pp else None)
    return summary


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, ensure_ascii=False))
