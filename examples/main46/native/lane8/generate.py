# SPDX-License-Identifier: Apache-2.0
"""Generate an opt-in two-layer lane8 provider overlay without editing the normal10 base."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
OPERATORS=HERE.parents[1]/"operators/q5_lane8"
LAYERS={8:7,17:8}
GUARD=256

def sha(data):
    return sha256(data).hexdigest()

def align64(x):
    return (x+63)&~63

def meta_loader(role,image):
    rows=json.loads((OPERATORS/"loader.json").read_bytes())
    return rows[image]

def align(x):
    return (x+255)&~255

def array(text,head):
    return re.search(re.escape(head)+r"\n(.*?)\n\};",text,re.S)[1]

def add(text,head,rows):
    old=array(text,head)
    return text.replace(head+"\n"+old,head+"\n"+old+"\n"+rows,1)

def command(index,args,sizes):
    ar=[]
    for arg in args:
        if isinstance(arg,int):
            ar.append(f"{{2,0,{arg},0}}")
        else:
            i,b=sizes[arg]
            ar.append(f"{{1,{i},0,{b}}}")
    return f"{{{index},{len(ar)},{{"+",".join(ar)+"}},"

def build(mode, base, weight_manifest):
    txt=(base/"gdn46_data.inc").read_text()
    weights=(base/"gdn_weights.inc").read_text()
    base_meta=json.loads((base/"images.json").read_bytes())
    known={
        "gdn46_data.inc":"c74eb7210e151689bf93acb26ca012f97232ad374a769febd915f6823b60e5b7",
        "gdn_weights.inc":"994cdd07a1cdcab799534602e126a6e7239a0b031a13be3313b0d6f537964eee",
        "images.json":"38c1e7c4c2d9db2613aefd1dd723cd0b7fc14f8e1bd9f9f4c9f238ea086092f9",
    }
    for file,digest in known.items():
        if sha((base/file).read_bytes())!=digest:
            raise ValueError("normal10 base "+file)
    builds=json.loads((OPERATORS/"manifest.json").read_bytes())["verification"]["built_images"]
    weights_meta=json.loads(weight_manifest.read_bytes())
    if weights_meta["schema"]!="k2rt.q5lane8.weights.v1" or set(weights_meta["layers"])!={"8","17"}:
        raise ValueError("weights manifest scope")
    meta=dict(mode=mode,original_capacities=base_meta["arena_bytes"],targets={},images=[])
    images={}
    items=[
        ("lane_encode","k2rt46_gdn_q5_lane8_encode_m1",False,(1,1,1,2,2),"encode"),
        ("lane_mac","k2rt46_w8_q5_partial_m1",True,(1,1,1,2,2),"mac"),
        ("lane_fold","k2rt46_gdn_q5_lane8_fuse_m1",False,(1,1,1,1,1,2,2),"fold"),
    ]
    # W5 MAC is already the IQ4 raw-dot image with the same bytes. The symbol
    # in the existing loader must be kept bound to the original IQ4 entry.
    # Reuse the resident IQ4 raw-dot image. Its bytes match the W5 raw-dot image.
    old_mac=base_meta["images"][13]
    if old_mac["role"]!="probe" or old_mac["raw_sha256"]!=builds["mac"]["bin"]["sha256"]:
        raise ValueError("stock MAC alias")
    indices={"lane_mac":13}
    del items[1]
    if mode=="canonical":
        items+= [
            ("lane_cmac","k2rt46_gdn_recurrent_cmac_m1",False,(1,1,1,1,2,2),"cmac"),
            ("lane_rms","k2rt46_gdn_post_canonical_rms_m1",False,(1,1,1,1,2,2),"rms"),
        ]
    for role,symbol,sd,args,image in items:
        raw=builds[image]["bin"]
        index=len(base_meta["images"])
        size=align64(raw["bytes"])
        receipt=meta_loader(role,image)
        if receipt["raw_sha256"]!=raw["sha256"] or receipt["loader_bytes"]!=size:
            raise ValueError("operator manifest drift")
        indices[role]=index
        images[role]=image
        img=dict(role=role,symbol=symbol,pc=0,engine="sdnn" if sd else "cl",clusters=4,cores=8 if sd else 16,
                 kinds=list(args),raw_bytes=raw["bytes"],elf_sha256=builds[image]["elf"]["sha256"],**receipt)
        base_meta["images"].append(img)
        kinds=",".join(map(str,args))
        txt=add(txt,"constexpr Image images[]={",
                f'{{"{role}","{symbol}","{img["loader_sha256"]}",{size},4,{img["cores"]},{int(sd)},{len(args)},{{{kinds}}}}},')
        meta["images"].append(img)
    orig_layers=array(txt,"constexpr Layer layers[]={")
    layers=[]
    region_sizes={}
    for layer,g in LAYERS.items():
        new=10+len(region_sizes)
        original=[]
        rng=r'\{"(\w+)",(\d+),(\d+),(\d+)\},'
        for r,a,o,b in re.findall(rng,array(txt,f"constexpr Region r{g}[]={{")):
            original.append((r,int(a),int(o),int(b)))
        assert len(original)>0
        arena_ends=[max(o+b+GUARD for _,a,o,b in original if a==arena) for arena in range(3)]
        rows=original.copy()
        def append(role,arena,size):
            at=align(arena_ends[arena])+GUARD
            rows.append((role,arena,at,size))
            arena_ends[arena]=at+size+GUARD
        # Reuse the two normal10 front weight slots without moving every subsequent tensor.
        for old,new_role,n in (("r4fw","lane_wlo",25165824),("r4fm_normal10","lane_h",1572864)):
            i,= [i for i,row in enumerate(rows) if row[0]==old]
            _,ar,off,size=rows[i]
            assert ar==0 and size>=n
            rows[i]=(new_role,ar,off,n)
        append("lane_whi",0,25165824)
        append("lane_q",2,65536)
        append("lane_aux",2,320)
        append("lane_plo",2,3145728)
        append("lane_phi",2,3145728)
        roles={r:(i,b) for i,(r,_,_,b) in enumerate(rows)}
        commands=[]
        front=[
            command(indices["lane_encode"],("x","lane_q","lane_aux",2048,12288),roles),
            command(13,("lane_plo","lane_wlo","lane_q",2048,12288),roles),
            command(13,("lane_phi","lane_whi","lane_q",2048,12288),roles),
            command(indices["lane_fold"],("lane_plo","lane_phi","lane_h","lane_aux","qkvz",2048,12288),roles),
        ]
        for parity in (0,1):
            body=array(txt,f"constexpr Command c{g}_{parity}[]={{").splitlines()
            assert body[0].startswith("{3,") and body[1].startswith("{15,")
            rest=body[2:]
            if mode=="canonical":
                # The joint offline replay used both replacements after
                # substituting the stock AVX2 QKVZ at both layers.
                rest=[re.sub(r'^\{12,',f'{{{indices["lane_rms"]},',x) for x in rest]
                rest=[re.sub(r'^\{16,',f'{{{indices["lane_cmac"]},',x) for x in rest]
            commands.append("\n".join([*front,*rest]))
        decl="\n".join([
            f"constexpr Region r{new}[]={{",
            *(f'{{"{r}",{a},{o},{b}}},' for r,a,o,b in rows),"};",
            f"constexpr uint8_t s{new}[]={{"+re.search(rf"constexpr uint8_t s{g}\[\]=\{{([^}}]+)\}};",txt)[1]+"};",
            *(f"constexpr Command c{new}_{i}[]={{\n{body}\n}};" for i,body in enumerate(commands)),
        ])+"\n"
        txt=txt.replace("constexpr Shape shapes[]={",decl+"constexpr Shape shapes[]={")
        old=next(x for x in array(txt,"constexpr Shape shapes[]={").splitlines() if f",r{g}," in x)
        new_shape=re.sub(rf"\b(r|s|c){g}\b|\bc{g}(?=_)",lambda m:m[0][0]+str(new),old)
        assert new_shape!=old and f",r{new}," in new_shape
        txt=add(txt,"constexpr Shape shapes[]={",new_shape)
        region_sizes[layer]=(new,align(arena_ends[0]),align(arena_ends[2]))
        meta["targets"][layer]=dict(pd=0,shape=new,old_shape=g,launches=len(commands[0].splitlines()),scratch_bytes=align(arena_ends[2]))
        entries=weights_meta["layers"][str(layer)]
        sizes={"lane_wlo":25165824,"lane_whi":25165824,"lane_h":1572864}
        if set(entries)!=set(sizes):
            raise ValueError("lane weights roles")
        paths=[]
        for role,n in sizes.items():
            pin=entries[role]
            if pin["bytes"]!=n or not re.fullmatch(r"[0-9a-f]{64}",pin["sha256"]):
                raise ValueError("lane weights identity")
            paths.append(dict(role=role,**pin))
        meta["targets"][layer]["weights"]=paths
        weights="\n".join(x for x in weights.splitlines() if not x.startswith((f'{{{layer},"r4fw",',f'{{{layer},"r4fm_normal10",')))
        for asset in paths:
            r=asset["role"]
            weights+=f'\n{{{layer},"{r}","gdn/lane8/l{layer:02d}/{r}.bin",{asset["bytes"]}ULL,"{asset["sha256"]}"}},'
    capacities=[row.copy() for row in base_meta["arena_bytes"]]
    rowpat=r'\{(\d+),(\d+),(\d+),\{(\d+),(\d+),(\d+)\}\},'
    original=[tuple(map(int,re.fullmatch(rowpat,row).groups())) for row in orig_layers.splitlines()]
    shifts=[0,0]
    for i,(layer,pd,shape,w,r,s) in enumerate(original):
        new,_,_=region_sizes.get(layer,(shape,0,0))
        layers.append(f"{{{layer},{pd},{new},{{{w+shifts[pd]},{r},{s}}}}},")
        if layer in region_sizes:
            boundary=original[i+1][3] if i+1<len(original) and original[i+1][1]==pd else capacities[pd][0]
            _,weight,scratch=region_sizes[layer]
            shifts[pd]+=weight-(boundary-w)
            capacities[pd][2]=max(capacities[pd][2],scratch)
    for pd in (0,1):
        capacities[pd][0]+=shifts[pd]
    txt=txt.replace(orig_layers,"\n".join(layers),1)
    orig_caps=array(txt,"constexpr uint64_t capacities[2][3]={")
    txt=txt.replace(orig_caps,"\n".join("{"+",".join(map(str,row))+"}," for row in capacities),1)
    meta["arena_bytes"]=capacities
    meta["delta_bytes"]=[[x-y for x,y in zip(a,b)] for a,b in zip(capacities,base_meta["arena_bytes"])]
    meta["launches"]=302
    meta["waits"]=30
    meta["image_count"]=17+len(images)
    base_meta["arena_bytes"]=capacities
    for entry in original:
        il,pd,_,_,_,_=entry
        row=next(v for v in base_meta["layers"] if v["layer"]==il)
        fields=next(tuple(map(int,m.groups())) for line in layers if (m:=re.fullmatch(rowpat,line)) and int(m[1])==il)
        row["base"]=list(fields[3:])
    for pd,roles in enumerate(base_meta["image_roles_by_pd"]):
        if pd==0:
            base_meta["image_roles_by_pd"][pd]=sorted(set(roles)|set(images))
    meta["images_by_role"]=images
    return txt,weights+"\n",meta,base_meta

def emit(mode,base,weights,out):
    txt,wts,meta,images=build(mode,base,weights)
    out.mkdir()
    for name,blob in {"gdn46_data.inc":txt,"gdn_weights.inc":wts,
        "plan.json":json.dumps(meta,sort_keys=True,indent=2)+"\n",
        "images.json":json.dumps(images,sort_keys=True,indent=2)+"\n"}.items():
        (out/name).write_text(blob,newline="\n")
    return meta

def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("lane","canonical"))
    cli.add_argument("base",type=Path)
    cli.add_argument("weights_manifest",type=Path)
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    result=emit(a.mode,a.base,a.weights_manifest,a.output)
    print(json.dumps(result,sort_keys=True))

if __name__=="__main__":
    main()
