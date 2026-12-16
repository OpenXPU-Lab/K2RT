# SPDX-License-Identifier: Apache-2.0
"""Verify a full graph, short L39 tail and true crop-to-zero."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from account import PLAN,PDS,row_order


def graph(rows,tail):
    events=[]
    for layer,role in PLAN:
        n=tail if layer==39 and role>0 else rows
        if not n:
            continue
        pd=PDS[layer]
        if n==1:
            events.append(f"K46 HC/shared layer={layer} role={role} pd={pd} ns=1 h2d=1 d2h=1")
        else:
            events.append(f"K46 HC rows layer={layer} role={role} pd={pd} rows={n} chunks={(n+7)//8} ns=1 h2d=1 d2h=1")
        if layer==39 and role==1:
            events.append(f"K2RT41 event=top8 seq=2 layer=39 status=0 valid=1 abi_us=1 rows={tail}")
    return "\n".join(events)+"\n"


def main():
    normal=graph(1,1)
    cropped=graph(32,0)
    short=graph(4,1)
    assert row_order(normal+cropped+short)==dict(single_graphs=1,multi_graphs=2,cropped_graphs=2,zero_tail_graphs=1)
    invalid=(
        normal+cropped+"K2RT41 event=top8 seq=2 layer=39 status=0 valid=1 abi_us=1 rows=1\n"+short,
        normal+cropped+short.replace("abi_us=1 rows=1","abi_us=1 rows=2"),
        normal+cropped+short.replace("layer=39 role=2","layer=38 role=2"),
    )
    for bad in invalid:
        try:
            row_order(bad)
        except ValueError:
            continue
        raise AssertionError("unexpected L39 crop acceptance")
    print("full, shortened and zero L39 output paths; three rejected graphs")


if __name__=="__main__":
    main()
