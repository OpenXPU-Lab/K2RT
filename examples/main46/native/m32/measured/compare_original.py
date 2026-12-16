# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
from verify import check

root=Path(sys.argv[1])
hy,=root.glob('*m53hy*')
read=lambda p:json.loads(p.read_bytes())
x=check(read(Path(__file__).with_name('records.json')))
v=read(hy/'verified.json')
p=read(hy/'pair53.json')
assert x['physical']==p['physical']=={k:v[k] for k in x['physical']}
assert x['hbm_sample_peak']==v['hbm_sample_peak']
assert [{k:y for k,y in h.items() if k!='phase'} for h in x['hits'] if h['phase']=='request']==v['request_hits']
assert p['same_sampled_ids'] and p['same_text'] and p['diagnostic']
for k in ('prompt_sha256','max_callback_rows'):
    assert x[k]==p[k], (k,x[k],p[k])
for role in ('cpu','hybrid'):
    assert {k:x[role][k] for k in p[role]}==p[role]
print('PASS physical totals, request hits, HBM, request identity and timings')
