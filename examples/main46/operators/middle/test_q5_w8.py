# SPDX-License-Identifier: Apache-2.0
"""Exercise the combined GDN W5 lowering with synthetic device view metadata."""
import argparse
from compiler.v04.commands import Launch,View,Wait

import q5_w8


def refuse(w5,views,caps,pd):
    try:
        q5_w8.build(w5,views,caps,pd)
    except ValueError:
        return
    raise AssertionError("invalid W5 GDN chain was accepted")


def check(w5):
    dimensions=q5_w8.requirements(w5)
    for pd in (0,1):
        views={k:View(pd,i,256,bytes_) for i,(k,bytes_) in enumerate(dimensions.items(),1)}
        caps={(pd,v.allocation):v.offset+v.size+256 for v in views.values()}
        chain=q5_w8.build(w5,views,caps,pd)
        assert len(chain)==12 and isinstance(chain[-1],Wait) and chain[-1].owner==pd
        assert all(isinstance(op,Launch) and op.owner==pd for op in chain[:-1])
        assert tuple(op.kernel.signature.layout[0] for op in chain[:-1])==q5_w8.ORDER
        for indices in ((0,8),(1,9),(2,10)):
            assert chain[indices[0]].kernel.symbol==chain[indices[1]].kernel.symbol
        assert chain[4].arguments[0]==views["history"] and chain[4].arguments[3]==views["next_history"]
        assert chain[6].arguments[0]==views["state"] and chain[6].arguments[2]==views["next_state"]
        assert chain[8].arguments[0]==views["mid"] and chain[10].arguments[3]==views["y"]
        qkvz=views["qkvz"]
        assert chain[4].arguments[1]==View(pd,qkvz.allocation,qkvz.offset,32768)
        assert chain[7].arguments[1]==View(pd,qkvz.allocation,qkvz.offset+32768,16384)
        exchanged=dict(views,history=views["next_history"],next_history=views["history"],
                       state=views["next_state"],next_state=views["state"])
        again=q5_w8.build(w5,exchanged,caps,pd)
        assert again[4].arguments[0]==views["next_history"] and again[6].arguments[0]==views["next_state"]
        refuse(w5,dict(views,next_state=views["state"]),caps,pd)
        refuse(w5,dict(views,qkvz=View(pd,qkvz.allocation,qkvz.offset+1,qkvz.size)),caps,pd)
        refuse(w5,dict(views,qkvz=View(pd^1,qkvz.allocation,qkvz.offset,qkvz.size)),caps,pd)
        refuse(w5,views,dict(caps)|{(pd,qkvz.allocation):qkvz.offset+qkvz.size-1},pd)
        refuse(w5,views,dict(caps)|{(pd,views["fw"].allocation):views["fw"].size},pd)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--w5-dir")
    args=parser.parse_args()
    check(q5_w8.load_w5(args.w5_dir))
    print("PASS: two PDs, both R/S assignments, 11 launches and one terminal wait, ten bad-span refusals")
