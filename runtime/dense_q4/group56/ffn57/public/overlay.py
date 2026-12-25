# SPDX-License-Identifier: Apache-2.0
"""Apply only to rendered ROOTS56 mode d, in a temporary tree."""
from pathlib import Path
from sys import argv
from shutil import copyfile

d=Path(__file__).resolve().parent
gg,src=map(Path,argv[1:])
def after(p,key,text):
    s=p.read_text()
    if s.count(key)!=1 or text in s: raise ValueError(key)
    p.write_text(s.replace(key,key+'\n'+text))
for file,out in [('native.inc',src/'ffn57.inc'),('k2rt_ffn57.h',src/'k2rt_ffn57.h'),
                 ('stats.inc',gg/'k2rt-branch.inc'),('graph.inc',gg/'k2rt-ffn57.inc')]:
    if out.exists(): raise ValueError(out)
    copyfile(d/file,out)
after(src/'dense_q4.cpp','#include "group56.inc"','#include "ffn57.inc"')
after(src/'exports.map','} K2RT_DENSE_Q4_1.0;','''
K2RT_DENSE_FFN57_1.0 {
    global: k2rt_dense_ffn57_run;
} K2RT_DENSE_GROUP56_1.0;''')
o=gg/'k2rt-owner.inc'
after(o,'#include "k2rt-scratch.inc"','#include "k2rt-branch.inc"')
after(o,'    int group_mode=0;','    Branch57 branch;')
after(o,'            if(!group_mode)std::fprintf(stderr,"K2RT_GROUP56_BYPASS reason=policy\\n");','            branch.setup(group_mode);')
after(o,'        const size_t grouped=captures[0]+captures[1]+2*(duo_gu+duo_kv);','        branch.finish();')
after(o,'ordinary[0] + ordinary[1] + grouped','                        + 3*branch.hits')
s=gg/'ggml-kunlun.cpp'
after(s,'#include "k2rt_dense_group56.h"','#include "k2rt_ffn57.h"')
after(s,'#include "k2rt-group.inc"','#include "k2rt-ffn57.inc"')
after(s,'        ActivationGraphScope activation_scope(c,graph);',
      '        Users57 readers(c->common.branch.mode && c->common.group_mode==2,graph);')
after(s,'            if (ggml_is_empty(t)) continue;', '            if(k2f_execute(c,graph,i,t,readers))continue;')
