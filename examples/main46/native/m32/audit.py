# SPDX-License-Identifier: Apache-2.0
"""Independently recompute K53 real expert grouping and dispatch from an archived trace."""
import collections, hashlib, json, re, struct, sys
from pathlib import Path

LAYERS = [7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39]
def need(b, reason):
    if not b: raise ValueError(reason)

def plan(rows):
    need(1<=len(rows)<=64 and all(len(set(r))==len(r)==8 and min(r)>=0 and max(r)<256 for r in rows),'Top8')
    by_expert = [[i for i,r in enumerate(rows) if e in r] for e in range(256)]
    first = max(by_expert,key=len)
    orig = list(range(len(rows)))
    if len(first)<32 or any(set.intersection(*(set(r) for r in rows[i:i+32])) for i in range(0,len(rows)-31,16)): return orig
    return first[:32]+[i for i in orig if i not in first[:32]]

def evaluate(rows, order):
    need(sorted(order)==list(range(len(rows))),'permutation')
    at=0
    tiles=[]
    while at<len(rows):
        first=order[at:at+32]
        full=sorted(set.intersection(*(set(rows[i]) for i in first))) if len(first)==32 else []
        selected=first if full else first[:16]
        h=collections.Counter(e for i in selected for e in rows[i])
        g=[sum(v//w if w==32 else v//w%2 for v in h.values()) for w in [4,8,16,32]]
        launches=len(selected)*36-sum(a*b for a,b in zip(g,[8,20,44,92]))
        tiles.append(dict(first=at,rows=len(selected),experts32=full,groups=g,launches=launches))
        at+=len(selected)
    return dict(tiles=tiles,launches=sum(t['launches'] for t in tiles),waits=4*len(tiles),
                g32=sum(len(t['experts32']) for t in tiles))

def inspect(layer,rows,order):
    need(plan(rows)==order,'row association')
    return dict(layer=layer,rows=len(rows),order=order,
                before=evaluate(rows,list(range(len(rows)))),after=evaluate(rows,order))

def cpu(base):
    evidence=json.loads((base/'route-evidence.json').read_bytes())
    out=[]
    for e in evidence:
        if e['first']:continue
        raw=(base/'trial12/trace'/e['route_file']).read_bytes()
        need(hashlib.sha256(raw).hexdigest()==e['route_sha256'] and len(raw)==(1 if e['layer']==39 else 60)*32,'cpu trace')
        rows=list(struct.iter_unpack('<8i',raw))
        d=inspect(e['layer'],rows,plan(rows))
        need([t['experts32'] for t in d['before']['tiles']]==[q['m32'] for q in evidence if q['layer']==e['layer']],'cpu baseline')
        out.append(d)
    need([d['layer'] for d in out]==LAYERS,'layers')
    return out

def hybrid(log):
    # Only for the repeat64 diagnostic with one 60-token prefill.
    stamps=re.findall(r'K53 layer=(\d+) rows=(\d+) verified=1 ids_order=([0-9a-f]+) ([0-9a-f]+)\n',log)
    calls=[tuple(map(int,c)) for c in re.findall(r'K2RT41 event=top8 seq=(\d+) layer=(\d+) status=0 valid=1 abi_us=\d+ rows=(\d+)',log)]
    need(len(calls)==log.count('K2RT41 event=top8 ') and [n for n,_,_ in calls]==list(range(len(calls))),'seq')
    need([(int(l),int(n)) for l,n,*_ in stamps]==[(l,n) for _,l,n in calls if n>1] and len(stamps)==log.count('K53 layer='),'K53 records')
    # Server warm-up may execute a graph before entering the listener.
    need(log.count('listening on http://127.0.0.1:')==1,'listener')
    prefix=log.split('listening on http://127.0.0.1:')[0]
    warm=prefix.count('K2RT41 event=top8 ')
    totals=collections.Counter()
    for _,l,n in calls[warm:]: totals[l]+=n
    need(totals=={l:60 if l!=39 else 1 for l in LAYERS},'request coverage')
    out=[]
    for index,(layer,n,src,order) in enumerate(stamps):
        need(1<int(n)<=64 and len(src)==16*int(n) and len(order)==2*int(n),'callback')
        d=inspect(int(layer),list(struct.iter_unpack('8B',bytes.fromhex(src))),list(bytes.fromhex(order)))
        d['startup']=index<prefix.count('K53 layer=')
        out.append(d)
    actual=re.findall(r'K46 batch layer=(\d+) pd=([01]) rows=(\d+) groups=(\d+) launches=(\d+) waits=4 status=0 first=(\d+) g4=(\d+) g8=(\d+) g16=(\d+) g32=(\d+) ',log)
    tiles=[(d['layer'],int(d['layer']>=22),t['rows'],sum(t['groups']),t['launches'],t['first'],*t['groups']) for d in out for t in d['after']['tiles']]
    need(len(tiles)==log.count('K46 batch layer=') and tiles==[tuple(map(int,t)) for t in actual],'actual batches')
    return out

if __name__=='__main__':
    out=cpu(Path(__file__).resolve().parents[1]/'hit53') if sys.argv[1:]==['cpu'] else hybrid(Path(sys.argv[1]).read_text(encoding='utf8'))
    print(json.dumps(dict(layers=out, totals={k:{n:sum(d[k][n] for d in out) for n in ('launches','waits','g32')} for k in ('before','after')}),indent=2))
