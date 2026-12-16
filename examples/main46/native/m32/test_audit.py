# SPDX-License-Identifier: Apache-2.0
"""Synthetic records test the audit logic, never used for hardware pricing."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import hybrid, plan, evaluate, LAYERS
from wide_account import account
import json

def generate():
    lines=['K43 resident_wsd=1 other_hbm=0']+['K41 pool=']*21+['listening on http://127.0.0.1:1']
    rows=[0,0]
    launches=[2,2]
    waits=2
    for seq,l in enumerate(LAYERS):
        n=60 if l!=39 else 1
        pd=int(l>=22)
        rows[pd]+=n
        if n==1:
            lines+=['K41 layer=39 pd=1 status=0 launches=36 waits=4 ns=1 copy_ns=1 validation_ns=1 stages=1,1,1,1 h2d=8256 d2h=60736','K42 wsd layer=39 pd=1 hits=8']
            launches[pd]+=36
            waits+=4
        else:
            values=[list(range(8*(j%2),8*(j%2)+8)) for j in range(n)]
            for j in range(4):values[j][0]=17
            for j in range(4,60,2):values[j][0]=17
            order=plan(values)
            assert order!=list(range(n))
            lines.append(f'K53 layer={l} rows={n} verified=1 ids_order={bytes(sum(values,[])).hex()} {bytes(order).hex()}')
            total=[0]*4
            for t in evaluate(values,order)['tiles']:
                a,b,c,d=t['groups']
                size=t['rows']
                lines.append(f"K46 batch layer={l} pd={pd} rows={size} groups={sum(t['groups'])} launches={t['launches']} waits=4 status=0 first={t['first']} g4={a} g8={b} g16={c} g32={d} ns=100 h2d={size*8256} d2h={size*60736} h_repair_h2d=0 x_zero_words=0 h_zero_words=0 dispatch=0 invalid_h_rows=0 retire=0 stages=1,1,1,1")
                total=[v+w for v,w in zip(total,t['groups'])]
                launches[pd]+=t['launches']
                waits+=4
            a,b,c,d=total
            lines.append(f'K46 routes layer={l} rows={n} groups={sum(total)} g4={a} g8={b} g16={c} g32={d}')
        lines.append(f'K2RT41 event=top8 seq={seq} layer={l} status=0 valid=1 abi_us=1 rows={n}')
    lines+=['K44 head ns=1','K2RT44 event=head status=0 ','K41 ready allocations=63 bindings=42 h2d_pd0=1 h2d_pd1=2 d2h=3',
            f'K41 closed=1 rc=0 pd0={rows[0]} pd1={rows[1]} launches={sum(launches)} waits={waits}',
            f'K41 before_close report_rc=0 attempts={sum(launches)} h2d={3+8256*sum(rows)+16384} d2h={3+60736*sum(rows)+993280} pending=0 ambiguous=0']
    return '\n'.join(lines)+'\n',[[n]+[0]*7 for n in launches]

if __name__=='__main__':
    x,delta=generate()
    assert len(hybrid(x))==16 and account(x,delta,LAYERS)['m32']==16
    for a,b in [('verified=1','verified=0'),('g32=1','g32=0'),('ids_order=','ids_order=ff'),('first=0','first=1'),('pending=0','pending=1')]:
        bad=x.replace(a,b,1)
        try:
            hybrid(bad)
            account(bad,delta,LAYERS)
        except ValueError:continue
        raise AssertionError(a)
    data=json.loads(Path(__file__).with_name('cpu-plan.json').read_bytes())
    for kind,expected in data['totals'].items():
        for metric,v in expected.items():
            assert sum(row[kind][metric] for row in data['layers'])==v
    print('PASS independent physical accounting and five negative controls')
