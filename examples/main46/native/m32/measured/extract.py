# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
import re
import sys

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def extract(work):
    origins = {}
    def raw(name):
        data = (root / name).read_bytes()
        origins[f"{arm}/{name}"] = sha(data)
        return data
    def get(name):
        return json.loads(raw(name))
    data = {}
    for arm, pattern in [('cpu', '*m53cpu*'), ('hybrid', '*m53hy*')]:
        root, = (work/'k2rt-main41').glob(pattern)
        log = raw('evidence/run/service/llama-server.log').decode('utf-8', errors='replace')
        start = get('evidence/run/startup.json')
        ready = get('evidence/run/ready.json')
        resp = get('evidence/run/cases/repeat-1/response.raw.json')
        task = get('evidence/task.json')
        ok = get('evidence/ok.json')
        cmd = start['engine_command']
        closed = get('evidence/run/closed.json')
        record = dict(request=get('evidence/run/cases/repeat-1/request.json'),
                      response={k:resp[k] for k in ('content','tokens','tokens_evaluated','tokens_predicted','timings','prompt')},
                      wall_reported_ms=get('evidence/run/measurements.json')['cases']['repeat-1']['wall_ms'],
                      start_ns=start['start_ns'], ready_ns=ready['api_ready_ns'],
                      options={k:cmd[cmd.index(k)+1] for k in ('-b','-ub','--threads','--threads-batch','--parallel','-c')},
                      weights=[[x['name'],x['bytes'],x['sha256']] for x in start['weights']['files']],
                      weights_rehashed=start['weights']['full_hash_checked_this_run'],
                      executables={k:v['sha256'] for k,v in start['files'].items()},
                      provider={k:v['sha256'] for k,v in start['provider_inputs'].items()},
                      retirement=[(x['exit_code'],x['signal_kill']) for x in closed['retired']],
                      layers=task['layers'])
        lines = []
        for line in log.splitlines():
            if 'listening on http://127.0.0.1:' in line:
                lines.append('listening on http://127.0.0.1:REDACTED')
            elif line.startswith(('K41 ', 'K42 wsd ', 'K43 resident_wsd=', 'K46 ', 'K53 layer=', 'K44 head ns=', 'K2RT44 event=head ', 'K2RT41 event=top8 ')):
                lines.append(re.sub(r'\b(handle|base)=\d+',r'\1=REDACTED',line))
            elif 'prompt eval time' in line:
                lines.append(line[line.index('prompt eval time'):])
        record['trace'] = '\n'.join(lines)+'\n'
        if arm == 'hybrid':
            snaps = {}
            for phase in ('start','exit'):
                snaps[phase] = []
                for pd in range(2):
                    tq = raw(f'evidence/{phase}/pd{pd}.tqinfo')
                    lines = [l.decode('ascii') for l in tq.splitlines() if re.fullmatch(rb'tq[0-7] : [A-Z]+(?: / \d+){6}|sse_errsv= *\d+',l)]
                    snaps[phase].append(lines)
            e = get('evidence/exit.json')
            close = get('closed.json')
            record['exit'] = {k:close[k] for k in ('passed','hold','exclusive','exit')}
            record['exit'].update(status=e['status'], holders=len(e['compute_holders']), locks=len(e['shared_locks']))
            record['queues'] = snaps
            record['hbm'] = [[[x[k] for k in ('hbm_pages','page_bytes','total_pages')] for x in s['domains']] for s in map(json.loads,raw('evidence/samples.jsonl').splitlines()) if 'domains' in s]
            for name in ('verified.json','pair53.json'):
                origins[name] = sha((root/name).read_bytes())
        data[arm] = record
    return dict(origins=origins, data=data)

if __name__ == '__main__':
    target = Path(__file__).with_name('records.json')
    target.write_text(json.dumps(extract(Path(sys.argv[1])),indent=2)+'\n',encoding='utf8')

