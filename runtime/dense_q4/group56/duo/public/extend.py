# SPDX-License-Identifier: MIT
"""Apply to the disposable Common copy after FIRST56."""
import shutil
from pathlib import Path
from hashlib import sha256
h=Path("include/kunlun/k200.h")
b=Path("src/q4-common.inc")
if sha256(h.read_bytes()).hexdigest()!="6d8b8e3aa6305e77ae9d848d1d35d05fb0551d2dabeceed023167be7e6a16667":
    raise ValueError("header drift")
sig="bool common_q4_duo56(CommonQ4Workspace&,int,void*,void*,const CommonQ4Weight&,const CommonQ4Weight&,const CommonQ4ActivationLease*,const void*,uint64_t);"
s=h.read_text()
key="    friend bool common_q4_first56("
if s.count(key)!=2:raise ValueError("friend")
s=s.replace(key,"    friend "+sig+"\n"+key)
s=s.replace("struct First56Counts {",sig+"\nuint64_t common_q4_duo56_count();\nstruct First56Counts {")
h.write_text(s)
s=b.read_text()
key='#include "first56.inc"'
if s.count(key)!=1:raise ValueError("anchor")
b.write_text(s.replace(key,key+'\n#include "duo56.inc"'))
shutil.copyfile(Path(__file__).with_name("duo56.inc"),"src/duo56.inc")
for p in (h,b,Path("src/duo56.inc")):print(sha256(p.read_bytes()).hexdigest(),p)
