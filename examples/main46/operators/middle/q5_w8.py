# SPDX-License-Identifier: Apache-2.0
"""Single-sequence M1 GDN with Q5_K W8 on both ends, using an existing owner."""
import importlib.util
from pathlib import Path

from compiler.v04.commands import View,Wait,check_view

if __package__:
    from . import gdn_middle
else:
    import gdn_middle

ORDER=("w5enc","w5mac","w5fold","d46ba","conv","packet","recurrent","post","w5enc","w5mac","w5fold")
TENSOR_BYTES={k:v for k,v in gdn_middle.SIZES.items() if k not in ("qkv","z","ba","mid")}


def load_w5(folder=None):
    """Load the sibling w5/w5.py, or an explicitly supplied code-only folder."""
    root=Path(folder) if folder is not None else Path(__file__).resolve().parent.parent/"w5"
    spec=importlib.util.spec_from_file_location("k2rt_gdn_w5",root/"w5.py")
    if spec is None or spec.loader is None:
        raise ValueError("missing sibling W5 graph adapter")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.FRONT+module.BACK)!=ORDER[:4]+ORDER[-3:]:
        raise ValueError("unexpected W5 graph version")
    return module


def requirements(w5):
    """Exact per-view byte counts. All are independent HBM ranges."""
    if {"x":8192,"qkvz":49152,"ba":256,"mid":16384,"y":8192}.items()-w5.SIZES.items():
        raise ValueError("W5 projection interface")
    return dict(w5.SIZES,**TENSOR_BYTES)


def build(w5,views,capacities,pd):
    """Lower 11 launches and one terminal wait; carry current/next R and S as distinct views."""
    if type(pd) is not int or pd not in (0,1):
        raise ValueError("GDN domain")
    sizes=requirements(w5)
    if set(views)!=set(sizes):
        raise ValueError("GDN W5 view inventory")
    spans=[]
    for key,size in sizes.items():
        v=views[key]
        if not isinstance(v,View) or v.owner!=pd or v.size!=size:
            raise ValueError("GDN W5 view "+key)
        check_view(v,capacities,alignment=256)
        spans.append((v.allocation,v.offset,v.offset+v.size))
    spans.sort()
    if any(a[0]==b[0] and b[1]<a[2] for a,b in zip(spans,spans[1:])):
        raise ValueError("overlapping GDN W5 views")
    qkvz=views["qkvz"]
    middle_views={k:views[k] for k in gdn_middle.SIZES if k not in ("qkv","z")}
    middle_views.update(qkv=View(pd,qkvz.allocation,qkvz.offset,32768),
                        z=View(pd,qkvz.allocation,qkvz.offset+32768,16384))
    launches=(*w5.front(views,capacities,pd),*gdn_middle.middle(middle_views,capacities,pd),
              *w5.back(views,capacities,pd))
    if tuple(op.kernel.signature.layout[0] for op in launches)!=ORDER:
        raise ValueError("W5 GDN stage ordering")
    return (*launches,Wait(pd))
