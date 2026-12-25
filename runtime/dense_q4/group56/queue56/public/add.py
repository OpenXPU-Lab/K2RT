# SPDX-License-Identifier: MIT
from pathlib import Path
from hashlib import sha256
import shutil
d=Path(__file__).resolve().parent
def pin(p,identity):
    if sha256(p.read_text().encode()).hexdigest()!=identity:raise ValueError(p)
def edit(s,x,y):
    if s.count(x)!=1:raise ValueError(x)
    return s.replace(x,y)
h=Path("include/kunlun/k200.h")
b=Path("src/q4-common.inc")
pin(h,"99c163d6c0f5866b360ad2260815017653ea98ea8fd0c986b7e7ef62943b230b")
pin(b,"602fb019a9d060e8e3213e5f1efd6b4ba17415be8b9c9cfc8cbec1db47b487d0")
pin(Path("src/k200.cpp"),"1adb5d623e5f27c48cecd2543d491dae61d44d5a7e50d08672db092b01f1a584")
spec=(d/'spec.inc').read_text()
sig='    friend '+spec.splitlines()[-1]+'\n'
s=edit(h.read_text(),'class Kernel {','class CommonQ4Workspace;\nclass Kernel;\n'+spec+'\nclass Kernel {')
for anchor in ('    friend bool swiglu_submit(',):
    s=edit(s,anchor,sig+anchor)
s=edit(s,'class CommonQ4Workspace {','class CommonQ4Workspace {\n'+sig)
h.write_text(s)
b.write_text(edit(b.read_text(),'#include "duo56.inc"','#include "duo56.inc"\n#include "queue56.inc"'))
shutil.copyfile(d/'queue56.inc','src/queue56.inc')
