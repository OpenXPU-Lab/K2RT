"""Lower the admitted Stream-scheduled signed projection to KL1 command bindings.

The compiler chooses the boundaries and resource lifetimes. Only dispatch bodies
with reviewed KL1 equivalents have a target implementation in this profile.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

KERNEL_DIGESTS = ("9be897003f670d076b0a4f1dfb77070039634144c373f82d187d7ab2dfcfcb28",
                  "86434d346c15137037ed9ac842b7f272e3985d10f5bbb44bac32b713c34610dd")
INPUTS = (("x",64),("w1",4096),("shift",64),("b",2048))
SIZES = {"x":64,"a":4160,"t":64,"b":2048,"y":128}

def check(condition,why):
    if not condition:
        raise ValueError(why)

def plan(text):
    executables=re.findall(r"^  stream.executable .*?^  }$", text, re.S|re.M)
    digests=tuple(hashlib.sha256(s.encode()).hexdigest() for s in executables)
    check(digests==KERNEL_DIGESTS,"no KL1 kernel matches the compiled numerical body")
    _,host=text.split("  util.func public @classify(",1)
    constants={k:int(v) for k,v in re.findall(r"(%\w+) = arith.constant (\d+) : index",host)}
    resources={}
    imports=re.findall(r"(%\w+) = stream.tensor.import [^\n]+? (%arg\d+) : .*?external>\{(%\w+)\}",host)
    check(len(imports)==len(INPUTS),"input count")
    for i,(var,arg,length) in enumerate(imports):
        name,size=INPUTS[i]
        check(arg==f"%arg{i}" and constants[length]==size,"input layout")
        resources[var]=name
    allocs=re.findall(r"(%\w+), (%\w+) = stream.resource.alloca [^\n]+?!stream.resource<(external|transient)>\{(%\w+)\}",host)
    check(len(allocs)==2,"allocator plan")
    for var,_,kind,length in allocs:
        name="t" if kind=="transient" else "y"
        check(name not in resources.values() and constants[length]==SIZES[name],"allocation type/size")
        resources[var]=name
    m=re.search(r"(%\w+) = stream.cmd.execute [^\n]+?with\((.*?)\) \{\n(.*?)\n    \} => !stream.timepoint",host,re.S)
    check(m is not None and host.count("stream.cmd.execute")==1,"one command list required")
    completion,args,body=m.groups()
    aliases={v:resources[k] for k,v in re.findall(r"(%\w+) as (%\w+):",args)}
    check(len(aliases)==6 and set(aliases.values())==set(resources.values()),"buffer bindings")
    commands=[]
    blocks=re.findall(r"      stream.cmd.dispatch (@\w+::@\w+) \{\n(.*?)\n      \}",body,re.S)
    check(len(blocks)==2 and body.count("stream.")==sum(b.count("stream.")+1 for _,b in blocks),
          "unrecognized command in this schedule")
    roles=[[("ro","x"),("ro","w1"),("ro","shift"),("wo","t")],
           [("ro","t"),("ro","b"),("wo","y")]]
    for i,(name,bindings) in enumerate(blocks):
        export=re.search(r"stream.executable.export public (@\w+)",executables[i])[1]
        check(name==f"@classify_dispatch_{i}::{export}","dispatch/export identity")
        fields=re.findall(r"(ro|wo) (%\w+)\[(%\w+) for (%\w+)\] : !stream.resource<(\w+)>\{(%\w+)\}",bindings)
        check(len(fields)==len(roles[i]) and len(bindings.splitlines())==len(fields),"operand count")
        logical=[]
        for (access,local,off,length,kind,total),(expected,role) in zip(fields,roles[i]):
            n=dict(INPUTS).get(role,SIZES.get(role))
            check(access==expected and aliases[local]==role and constants[off]==0 and
                  constants[length]==constants[total]==n and kind==("transient" if role=="t" else "external"),
                  "dispatch buffer identity, lifetime or range")
            logical.append(role)
        # The KL1 stage-1 ABI stores per-channel shifts after the first weights.
        physical=[("a" if role=="w1" else role) for role in logical if role!="shift"]
        commands.append(dict(stage=i+1,logical=logical,physical=physical))
    tmpvar=next(var for var,r in resources.items() if r=="t")
    outvar=next(var for var,r in resources.items() if r=="y")
    check(f"await({completion}) => {tmpvar} :" in host,"transient completion")
    check(re.search(r"stream.timepoint.await %\w+ => "+outvar+r" :",host),"output completion")
    check("stream.cmd.copy" not in host and "stream.cmd.fill" not in host,"unplanned host command")
    # This bring-up adapter has no general MLIR interpreter. Bind the entire
    # reviewed host program, including joins, exported shapes and returned SSA.
    check(hashlib.sha256(host.strip().encode()).hexdigest()==
          "c46a7516d9dfd82e2e95822e6348e7104291140a184de1a695088f96455b7b7c",
          "unreviewed host program; inspect the compiler's new schedule")
    return dict(stages=commands,logical_transient_bytes=SIZES["t"],output_bytes=SIZES["y"],
                kernel_digests=digests,packed_weight_fields={"w1":[0,4096],"shift":[4096,64]})

def specialize(p,template,rows16=False):
    sizes=SIZES.copy()
    if rows16:
        sizes.update(t=1024,y=1024)
        template=template.replace("%n128 = arith.constant 128 : index","%n1024 = arith.constant 1024 : index")
        template=template.replace("kl1-pd1-q","kl1-pd1-rows16-q")
    start=template.index("    hal.command_buffer.dispatch<")
    end=template.index("    hal.command_buffer.finalize<",start)
    lines=[]
    for i,stage in enumerate(p["stages"]):
        if i:
            lines.extend(['    hal.command_buffer.execution_barrier<%c : !hal.command_buffer>',
                          '      source("Dispatch") target("Dispatch") flags("None")'])
        bindings=", ".join(f"(%{name} : !hal.buffer)[%z, %n{sizes[name]}]" for name in stage["physical"])
        lines.extend(["    hal.command_buffer.dispatch<%c : !hal.command_buffer>",
                      f'      target(%e{stage["stage"]} : !hal.executable)[%ord] workgroups([%one, %one, %one])',
                      f"      bindings([{bindings}]) flags(None)"])
    return template[:start]+"\n".join(lines)+"\n"+template[end:]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stream",type=Path);p.add_argument("template",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args()
    result=plan(args.stream.read_text(encoding="utf-8"))
    rows16=os.environ.get("K2RT_ROWS16")=="1"
    if rows16:
        result["layout"]={"name":"rows16","output_line_bytes":64,"workers":16,
                          "physical_bytes":dict(SIZES,t=1024,y=1024),
                          "live_bytes_per_line":{"t":4,"y":8},"padding":"zero"}
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"plan.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    (args.out/"scheduled.mlir.in").write_bytes(specialize(result,args.template.read_text(),rows16).encode())
if __name__=="__main__":
    main()

