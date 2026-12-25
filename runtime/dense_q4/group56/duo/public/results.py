# SPDX-License-Identifier: Apache-2.0
"""Validate DUO56 component logs. Times cover call entry to return only."""
import json,sys
from pathlib import Path

def need(p, label):
    if not p: raise ValueError(label)

def validate(x):
    ff='ff' in x
    need(ff!=('kv' in x) and x['m']==1 and type(x['check']) is bool,'shape')
    need(x['ff'] in (5632,6144) if ff else x['kv']==256,'width')
    need(x['same_words_per_comparison']==(x['ff']*3+2048 if ff else 2560),'words')
    need(x['arms']==['original','capture','duo'] and x['projection_waits']==[3,3,2] and
        x['slot59']==([2,2,1] if ff else [3,3,2]) and x['slot57']==([3,2,2] if ff else [3,1,1]) and
        x['duo']==[0,0,1],'schedule')
    e=x['events']
    order='ABC' if x['check'] else 'ABCABBABAABBCCBCBBCACCACAAC'
    need(x['runs']==len(e)==len(order) and ''.join(k for k,v in e)==order and
         all(type(v) is int and v>0 for k,v in e),'timing')
    result={'kind':'ffn' if ff else 'qkv','width':x.get('ff',256),'check':x['check'],'pairs':[]}
    for i in range(3,len(order),4):
        a,b=sorted(set(order[i:i+4]))
        va,vb=[sum(ns for arm,ns in e[i:i+4] if arm==k) for k in (a,b)]
        result['pairs'].append(dict(order=order[i:i+4],baseline=a,candidate=b,
            baseline_total_ns=va,candidate_total_ns=vb,delta_pct=100*(vb-va)/va))
    return result

if __name__=='__main__':
    need(len(sys.argv)>1,'results.py LOG.json ...')
    for f in sys.argv[1:]:
        print(json.dumps(validate(json.loads(Path(f).read_bytes())),sort_keys=True))
