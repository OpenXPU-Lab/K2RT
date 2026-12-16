# SPDX-License-Identifier: Apache-2.0
"""Replay archived offline overlap controls and reject inconsistent interval evidence."""
from pathlib import Path
import re, json, hashlib
from evidence import analyse, require

here=Path(__file__).resolve().parent
log=(here/'offline.log').read_text()
results={}
for name,digest in re.findall(r'^([\w.]+) ([0-9a-f]{64})$',log,re.M):
    require(hashlib.sha256((here/'stage'/name).read_bytes()).hexdigest()==digest,name)
arms=re.findall(r'^([a-f0-9]{64})  trace.txt$',log,re.M)
require(len(arms)==3 and len(set(arms))==1,'arm count or trace mismatch')
traces={}
for line in log.splitlines():
    if line.startswith('Host test '):mode=line.split()[-1]
    if line.startswith('K52 prep '):
        arm=int(line.split('overlap=')[1].split()[0])
        traces.setdefault((arm,mode),[]).append(line)
require(len(traces)==4,'control count')
for (arm,mode),lines in traces.items():
    stats=analyse(lines,arm if mode=='delayed' else None)
    require(stats['plans']==7,'number of eligible transitions')
    results[f'{mode}_{arm}']=stats
real=traces[1,'delayed'][0]
for broken in (re.sub('intersection_ns=\\d+', 'intersection_ns=-1',real),
               real.replace('overlap=1','overlap=0'),
               re.sub('spans=\\d+,\\d+;', 'spans=',real),
               re.sub('begin=\\d+', 'begin=0',real)):
    try:analyse([broken])
    except ValueError:continue
    raise RuntimeError('corruption accepted')
print(json.dumps(dict(offline=True,trace=arms[0],arms=results,negative=4),indent=2))
