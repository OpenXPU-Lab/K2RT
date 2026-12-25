# SPDX-License-Identifier: MIT
"""Apply to a disposable copy of the pinned EVO55 Common source."""
from pathlib import Path
import hashlib
import shutil

def edit(s,x,y,n=1):
    if s.count(x)!=n: raise ValueError((x,s.count(x)))
    return s.replace(x,y)

h=Path("include/kunlun/k200.h")
b=Path("src/q4-common.inc")
a=Path("src/q4-activation.inc")
if hashlib.sha256(b.read_bytes()).hexdigest()!="f10a3217db5fa99576f099958c5b8bb376109c484660f1c430cbec25e9cd24cc":
    raise ValueError("Requires the EVO55 source, before any capture changes")
sig="bool common_q4_first56(CommonQ4Workspace&,int,void*,const CommonQ4Weight&,const void*,int,uint64_t,CommonQ4ActivationLease&);"
key="    friend bool common_q4_prepare("
s=edit(h.read_text(),key,"    friend "+sig+"\n"+key,2)
key="bool common_q4_prepare(CommonQ4Workspace &, int device,"
s=edit(s,key,"struct First56Counts { uint64_t m1,pp,ready,done,handoffs; };\nFirst56Counts common_q4_counts56();\n"+sig+"\n"+key)
h.write_text(s)
s=b.read_text()
key="struct CommonQ4ActivationLease::Impl {"
s=edit(s,key,"static thread_local First56Counts first56_counts{};\nFirst56Counts common_q4_counts56(){return first56_counts;}\n"+key)
key="native_arg(m), native_arg(k)}, 8);\n        return 2;"
s=edit(s,key,"native_arg(m), native_arg(k)}, 8);\n        ++first56_counts.pp;\n        return 2;")
key="native_arg(input), native_arg(k_val)}, 16);"
s=edit(s,key,key+"\n            ++first56_counts.m1;")
key="            check(xpu_wait());\n        }\n        s.last_values = "
s=edit(s,key,"            check(xpu_wait()); ++first56_counts.done;\n        }\n        s.last_values = ",2)
key='#include "q4-activation.inc"'
s=edit(s,key,key+'\n#include "first56.inc"')
b.write_text(s)
s=a.read_text()
key="native_arg(input), native_arg(k)}, 16);"
s=edit(s,key,key+"\n        ++first56_counts.m1;")
s=edit(s,"if (!s.prepare_only) check(xpu_wait());","if (!s.prepare_only) { check(xpu_wait()); ++first56_counts.ready; }",2)
a.write_text(s)
shutil.copyfile(Path(__file__).with_name("first56.inc"),"src/first56.inc")
for p in (h,b,a,Path("src/first56.inc")):print(hashlib.sha256(p.read_bytes()).hexdigest(),p)
