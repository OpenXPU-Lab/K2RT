# SPDX-License-Identifier: Apache-2.0
"""Read the reviewed P17 last-layer layout. No device, model or private probe import."""
import math
import struct

from .compact import graph_inventory
from .integrity import blob, canon, digest, document, require, sha, subset
from .metrics import row
from .trace import trace

# Only the reviewed diagnostic has this unversioned binary layout.
DENSE = "libk2rt_dense_q4.so"
PROBE = "66506c83e7c50a2bd1821ed3ced9758cfd91e45e20ce32c32158a5b177499280"
BASE = "ab56581cf49047762b9aa5b810142cafd00983a0c77ab7b3b5e352ae992267e4"
STAGES = ("block_input","attention_projection","residual_1","ffn_rms","ffn_scaled",
          "gate","up","swiglu","down","residual_2","final_rms")


def unpack_bits(bits):
    return struct.unpack("<f",struct.pack("<I",bits))[0]


def scale_check(source,output,eps):
    """A scalar witness only. No claim about the reduction or reciprocal instruction."""
    reference = 1/math.sqrt(math.fsum(x*x for x in source)/len(source)+eps)
    center = struct.unpack("<I",struct.pack("<f",reference))[0]
    matches = []
    for bits in range(max(1,center-4),min(0x7f800000,center+5)):
        scale = unpack_bits(bits)
        if struct.pack("<%df"%len(source),*(scale*x for x in source))==output:
            matches.append(f"{bits:08x}")
    return dict(nearest=f"{center:08x}",tested_radius=4,matches=matches)


def decode(raw,ff,epsilon_bits):
    require(type(ff) is int and ff in (5632,6144) and len(raw)==4*(8*2048+3*ff),
            "last-layer layout")
    require(type(epsilon_bits) is int and 0<epsilon_bits<0x7f800000,"epsilon")
    eps = unpack_bits(epsilon_bits)
    slices,values = [],[]
    offset = 0
    for i in range(len(STAGES)):
        end = offset+4*(ff if 5<=i<=7 else 2048)
        slices.append(raw[offset:end])
        values.append(row(slices[-1]))
        offset = end
    residuals = {}
    for left,right,out in ((0,1,2),(2,8,9)):
        expected = struct.pack("<2048f",*(x+y for x,y in zip(values[left],values[right],strict=True)))
        residuals[STAGES[out]] = expected==slices[out]
    return dict(stage_sha256=[sha(s) for s in slices],residuals=residuals,
                scales={STAGES[j]:scale_check(values[j-1],slices[j],eps) for j in (3,10)})


def compare(a,b,ff,epsilon_bits):
    checks = [decode(raw,ff,epsilon_bits) for raw in (a,b)]
    taps = [(i,name,ff if 5<=i<=7 else 2048) for i,name in enumerate(STAGES)]
    result = trace(taps,a,b)
    first = result["first_observed"]
    offset = None
    if first is not None:
        offset = sum(t[-1] for t in taps[:first["tap"][0]])+first["first_channel"]
    return dict(result,first_word=offset,order=["all","last"],checks=checks,
                residuals_exact=all(all(c["residuals"].values()) for c in checks),
                implementation_isolated=False,deploy=False,price=None)


def arm(folder,ids,item,original,inventory,program):
    tag = item["tag"]
    require(tag in ("m00","m10","t00","t10") and original["tag"]==tag, "arm")
    for key in ("outputs","report","launches","submitted","heads","events","cuts",
                "flash","live","stats","boot"):
        require(canon(item[key])==canon(original[key]), "parent "+key)
    meta = item["trace"]
    digest(original["receipt"])
    require(original["receipt"]==meta["compared"]==inventory["receipt"], "parent receipt")
    require(canon(item["launches"])==canon(inventory["launches"]), "launch count")
    exit_doc = document(folder/"exit.json",item["receipt"])
    subset(exit_doc,dict(rc=0,label="n55inspect_layer_"+tag+"_graph",launches=item["launches"]))
    queues = exit_doc["by_queue"]
    require(type(queues) is list and len(queues)==8 and all(type(n) is int and n>=0 for n in queues)
            and sum(queues)==item["launches"]>0, "queue counts")
    files = exit_doc["files"]
    require(set(item["outputs"])=={"hidden.f32","scores.f32"}, "streams")
    subset(files,dict(item["outputs"],out=item["report"],**{"cut17.f32":meta["activation"]}))
    report = document(folder/"out",item["report"])
    plan = report["plan"]
    src = plan["source"]
    layers,ff = (42,6144) if tag[0]=="m" else (22,5632)
    subset(src,dict(layers=layers,ff=ff))
    mode = int(tag[1])
    subset(plan,dict(prefix=17,selection=mode,dirty=0))
    subset(report,dict(paths=[0]*8,arena=item["live"],workspace=item["stats"]["workspace"],
                       submissions=item["submitted"],heads=item["heads"],flash=item["flash"],
                       truncations=item["cuts"]))
    require(len(report["events"])==item["events"],"event count")
    pins = dict(kind="graph",identity=program,contract=original["receipt"],model=report["model"],
                input=report["input"],receipt=item["report"],plan=sha(canon(plan).encode()),
                hidden=files["hidden.f32"],scores=files["scores.f32"])
    recorded = inventory["rows"]
    _,sequence,rows = graph_inventory(pins,report,ids,recorded["hidden.f32"],recorded["scores.f32"])
    size = 4*(8*2048+3*ff)
    require(type(meta["readback"]) is int and meta["readback"]==size,"readback")
    data = blob(folder/"cut17.f32",meta["activation"],size)
    return dict(raw=data,ff=ff,eps=src["eps"],sequence=sequence,model=report["model"],layer=layers-1,
                rows=rows,source=src)


def review(index,key,parent,positions,positions_key,plans):
    diagnostic = document(index,key)
    previous = document(parent,diagnostic["predecessor"])
    inventory = document(positions,positions_key)
    program = diagnostic["program"]
    digest(program)
    require(program==previous["program"] and diagnostic["libraries"][DENSE]==PROBE and
            previous["libraries"][DENSE]==BASE and
            diagnostic["libraries"]==dict(previous["libraries"],**{DENSE:PROBE}), "diagnostic build")
    current = diagnostic["arms"]
    tags = {"m00","m10","t00","t10"}
    require(len(current)==4 and {a["tag"] for a in current}==tags,"four arms")
    result = {}
    for tag in sorted(tags):
        prior, = [a for a in previous["arms"] if a["tag"]==tag]
        item, = [a for a in current if a["tag"]==tag]
        result[tag] = arm(index.parent/("n55inspect_layer_"+tag+"_graph"),plans/tag/"input.i32",
                          item,prior,inventory[tag],program)
    require(canon(diagnostic["physical"])==canon([sum(a["launches"] for a in current),0,0]),
            "physical inventory")
    pairs = {}
    for k in ("m","t"):
        a,b = (result[k+s] for s in ("00","10"))
        require(all(canon(a[t])==canon(b[t]) for t in ("sequence","model","ff","eps","layer")),
                "model or history")
        # The ALL and LAST inputs are separate files. Their physical file stamps may differ.
        def common(src):
            return {name:value for name,value in src.items() if name!="input"}
        require(canon(common(a["source"]))==canon(common(b["source"])),"source drift")
        shared = sorted(a["rows"].keys() & b["rows"].keys())
        changes = {key:[list(i) for i in shared if a["rows"][i][j]!=b["rows"][i][j]]
                   for j,key in enumerate(("hidden","scores"))}
        pairs[k] = dict(compare(a["raw"],b["raw"],a["ff"],a["eps"]),layer=a["layer"],
                        position=16,shared=len(shared),endpoint_changes=changes)
    return dict(schema="layer.p17.v1",manifest=key,parent=diagnostic["predecessor"],
                inventory=positions_key,stages=STAGES,pairs=pairs,raw_endpoints_rechecked=False,
                deploy=False,price=None)
