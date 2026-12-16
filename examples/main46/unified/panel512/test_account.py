# SPDX-License-Identifier: Apache-2.0
"""Replay exact panel and owner accounting, including malformed counter paths."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from account import LAYERS,events,reconcile,totals


HEALTH = "pending=0 ambiguous=0 pinned=3 failed=0 status=0 sdk=0"


def receive(stream):
    log=[]
    for n in range(1,17):
        for layer in LAYERS:
            panels=n*4
            if stream:
                log.append(f"K46 qsa_tile layer={layer} rows=32 panels={panels} retained={panels-4}")
            log.append(f"K46 qsa_direct_multi layer={layer} rows=32 physical_keys=544 visible_peak={n*32} "
                       f"panels={panels} launches={panels*3} waits={panels*3}")
    log="\n".join(log)
    cost=totals(events(log,stream))
    c=cost["launches"]
    log+=f"\nK41 closed=1 rc=0 pd0=0 pd1=0 launches={c+7} waits={c+4}"
    log+=f"\nK41 before_close report_rc=0 attempts={c+7} h2d={cost['h2d']+1} d2h={cost['d2h']+2} {HEALTH}\n"
    return log, [[c+3,4,0,0,0,0,0,0],[1,0,0,0,0,0,0,0]]


def mock(log,delta,layers):
    assert "launches=7 waits=4\n" in log and f"attempts=7 h2d=1 d2h=2 {HEALTH}\n" in log
    assert delta==[[7,0,0,0,0,0,0,0],[1,0,0,0,0,0,0,0]] and layers==LAYERS
    return dict(submissions=8,waits=5,hot_h2d=1,hot_d2h=2)


control,trial=[reconcile(mock,*receive(stream),LAYERS,stream,True) for stream in (False,True)]
assert control["submissions"]==trial["submissions"]==16328
assert control["hot_d2h"]==trial["hot_d2h"]
assert control["hot_h2d"]-trial["hot_h2d"]==632832000
log,delta=receive(True)
for tampered in (log.replace("retained=60","retained=59",1),
                 log.replace("rows=32 panels=64","rows=31 panels=64",1),
                 log[:log.rindex("h2d=")]+f"h2d=0 d2h=0 {HEALTH}\n"):
    try:
        reconcile(mock,tampered,delta,LAYERS,True,True)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted tampered panel receipt")
print(control["qsa_panel512"]["totals"],trial["qsa_panel512"]["totals"])

for token in HEALTH.split():
    bad = token.split("=")[0] + "=1"
    for trace in (log.replace(token, bad), log.replace(token, "")):
        try:
            reconcile(mock, trace, delta, LAYERS, True)
        except ValueError:
            continue
        raise AssertionError(token)
