# SPDX-License-Identifier: Apache-2.0
"""Generate the fixed dual-domain HC40 owner layout from public SHA ledgers."""
import json

WEIGHTS=tuple(f"{leg}-{role}" for leg in ("attn","ffn")
              for role in ("whd","dhd","whu","dhu"))+tuple(
                  f"shared-{role}" for role in ("wgu","dgu","wdown","ddown","gate"))
WEIGHT_SIZES=(2359296,147456,2097152,131072)*2+(2097152,131072,1048576,65536,8192)
HC=(32768,262144,16384,1152,1024,64,8192,512,32768,8192)
SHARED=(8192,65536,4096,4096,2048,16384,1024,8192,8192)
IMAGE_ROLES=(("hc","encode","pppu"),("hc","ordered","pppuupp"),("hc","epi","ppppu"),
             ("hc","p16","pppuupp"),("shared","encode","pppu"),("shared","epi","ppppu"))
PDS=(0,)*22+(1,)*18


def ledger_extent(at,n):
    if at % 256 or n <= 0:
        raise ValueError("HC40 layout extent")
    return at+256,(at+256+n+511)&~255


def scratch(sizes):
    views=[]
    end=0
    for n in sizes:
        off,end=ledger_extent(end,n)
        views.append((off,n))
    return views,end


def generate(manifest):
    if len(manifest["layers"])!=40:
        raise ValueError("HC40 model extent")
    at=[0,0]
    layers=[]
    for i,row in enumerate(manifest["layers"]):
        if row["layer"]!=i or set(row["outputs"])!=set(WEIGHTS):
            raise ValueError("HC40 model roles")
        pd=PDS[i]
        assets=[]
        for role,size in zip(WEIGHTS,WEIGHT_SIZES):
            n,pin=row["outputs"][role]
            if n!=size or len(pin)!=64 or any(c not in "0123456789abcdef" for c in pin):
                raise ValueError("HC40 plane identity")
            offset,at[pd]=ledger_extent(at[pd],n)
            assets.append((f"hc40/weights/l{i:02}/{role}.bin",offset,n,pin))
        layers.append((pd,assets))
    a,ae=scratch(HC)
    b,be=scratch(SHARED)
    lines=["namespace hc46_plan {",
           "struct Asset { const char *file; uint64_t offset; unsigned bytes; const char *sha; };",
           "struct Layer { unsigned pd; Asset weight[13]; };",
           "struct Span { uint64_t offset; unsigned bytes; };","constexpr unsigned program_limit=56;",
           f"constexpr uint64_t arena[]={{{at[0]},{at[1]}}};",
           f"constexpr uint64_t scratch={max(ae,be)};","constexpr Layer layers[]={"]
    for pd,assets in layers:
        lines.append(f"{{{pd},{{")
        for path,off,n,h in assets:
            lines.append(f'{{"{path}",{off},{n},"{h}"}},')
        lines.append("}},")
    lines.append("};")
    for role,views in (("hc_scratch",a),("shared_scratch",b)):
        rendered=",".join(f"{{{off},{n}}}" for off,n in views)
        lines.append(f"constexpr Span {role}[]={{{rendered}}};")
    lines.append("constexpr plan::Image image[]={")
    for family,role,args in IMAGE_ROLES:
        name=family+"-"+role
        m=manifest[name]
        expected="sdnn" if role in ("ordered","p16") else "cl"
        if m["engine"]!=expected or m["pc"]!=0 or m["clusters"]!=4 or m["cores"]!=(8 if expected=="sdnn" else 16):
            raise ValueError("HC40 image ABI")
        kinds=",".join("K2RT_V04_PTR" if x=="p" else "K2RT_V04_U32" for x in args)
        strings=",".join(json.dumps(v) for v in ["hc46/"+name+".bin",m["symbol"],m["loader_sha256"]])
        lines.append(f'{{{strings},{m["loader_bytes"]},{m["cores"]},{len(args)},{{{kinds}}}}},')
    lines.extend(("};","}"))
    return "\n".join(lines)+"\n"
