# SPDX-License-Identifier: Apache-2.0
"""Lower one QK -> softmax -> PV panel on the primary stream of PD0."""
from pathlib import Path


def once(s, key, value):
    if s.count(key) != 1:
        raise ValueError("Expected one occurrence of " + key)
    return s.replace(key, value)


def owner(files, root):
    header = Path(root) / "native/kl1/ordered_chain.h"
    s = files["qsa_owner.inc"].decode()
    s = once(s, "k2rt_v04_graph_command cmd[6]{};",
             "k2rt::kl1::OrderedChain<3> chain;")
    s = once(s, "        cmd[j].kind=", """        k2rt_v04_graph_command op{};
        check(j==0 || chain.size()==j/2+1,"QSA chain order");
        op.kind=""")
    s = once(s, "cmd[j+1].kind=K2RT_V04_GRAPH_WAIT;",
             'check(chain.append(op),"QSA chain shape");')
    s = s.replace("cmd[j].", "op.")
    s = once(s, "s,cmd,6,&qsa_graph_", "s,chain.data(),chain.size(),&qsa_graph_")
    s = once(s, "after.waits-before.waits==3", "after.waits-before.waits==1")
    s = once(s, "expected_waits+=3;", "expected_waits+=1;")
    s = once(s, "++qsa_calls_;", """++qsa_calls_;
    std::fprintf(stderr,"K46 ordered_qsa panel=%llu launches=%llu waits=%llu\\n",
        (unsigned long long)qsa_calls_,(unsigned long long)(after.launches-before.launches),
        (unsigned long long)(after.waits-before.waits));""")
    files["qsa_owner.inc"] = s.encode()
    files["ordered_chain.h"] = header.read_bytes()
    files["resident.cpp"] = b'#include "ordered_chain.h"\n' + files["resident.cpp"]
    return files
