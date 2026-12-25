# SPDX-License-Identifier: Apache-2.0
"""Separate 128/129 CPU controls from the pinned four-mode block75 parent."""
from pathlib import Path
import sys

from .integrity import canon, require, sha
from .block import SOURCE

HERE=Path(__file__).resolve().parent
SHAPES={"ALL":(512,512),"SPLIT":(512,64),"W128":(512,128),"W129":(512,129),
        "U128":(256,128),"U129":(256,129)}


def render(raw):
    require(sha(raw)==SOURCE,"original source")
    src=raw.decode("ascii")
    def edit(old,new):
        nonlocal src
        require(src.count(old)==1,"source marker")
        src=src.replace(old,new)
    edit("MASK|ALL|SPLIT|CAP64","ALL|SPLIT|W128|W129|U128|U129")
    edit('mode=="MASK" || mode=="ALL" || mode=="SPLIT" || mode=="CAP64"',
         'mode=="ALL" || mode=="SPLIT" || mode=="W128" || mode=="W129" || mode=="U128" || mode=="U129"')
    edit('mode=="CAP64" ? 64 : 512','mode[0]==\'U\' ? 256 : 512')
    edit('const int width = mode=="CAP64" || mode=="SPLIT" ? 64 : 512;',
         'const int step = mode=="ALL" ? 512 : mode=="SPLIT" ? 64 : mode.back()==\'8\' ? 128 : 129;')
    edit('mode=="MASK" ? 256 : 0','0')
    edit('from+=width) {','from+=step) {\n            const int width=std::min(step,context_size-from);')
    return src.replace("block75","wide76").encode("ascii")


def expected(p,mode,layout):
    cap,m=SHAPES[mode]
    require(layout in ("raw","repack"),"layout")
    rows=[dict(op="manifest",schema="wide76.v1",model=p["model"],input=p["input"],
        mode=mode,layout=layout,vocab=p["vocab"],ctx=512,batch=cap,ubatch=cap,
        threads=4,kv="f16",fa=True)]
    for start in range(0,512,m):
        end=min(512,start+m)
        rows.append(dict(op="append",at=start,m=end-start,skip=0,cursor=end,emitted=end))
    return rows+[dict(op="complete",rows=512,bytes=2048*p["vocab"])]


def verify(p,mode,layout,events):
    require(canon(events)==canon(expected(p,mode,layout)),"wide calls")
    return [e["m"] for e in events[1:-1]]


if __name__=="__main__":
    _,output=sys.argv
    data=render((HERE.parent/"native"/"cpu_block.cpp").read_bytes())
    with Path(output).open("xb") as f:
        require(f.write(data)==len(data),"short write")
    print(sha(data))
