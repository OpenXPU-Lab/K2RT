"""Replay the original GGML CPU GDN graph on captured device-boundary inputs."""
import argparse
from array import array
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

H=Path(__file__).resolve().parent
INDEX=H.parent/"native/weights/source-index.json"
INDEX_PIN="0b5bd269054f1f45181a90c52391b28ce8b6b123338ff9c7feaf30e9f2801a33"
HEADER=struct.Struct("<8s5I")
EXTENTS={"x":8192,"r":98304,"s":2097152,"y":8192,"next-r":98304,"next-s":2097152}
TENSORS={"qkvz":"input","baw":"control","taps":"taps","dt":"dt",
         "a":"decay","norm":"rms","out":"output"}
# Independent CPU native GGML/4t, prior per-layer quantization and arithmetic
# contracts are near-equivalent; use fixed gates for this capture.
GATES={"y":(1e-4,3e-4),"next-r":(1e-4,3e-4),"next-s":(1e-4,3e-4)}

def digest(b):
    return sha256(b).hexdigest()

def read_pin(path,pin):
    b=path.read_bytes()
    if digest(b)!=pin: raise ValueError(f"digest {path}")
    return b

def metric(actual,expected):
    a=array("f"); e=array("f")
    a.frombytes(actual); e.frombytes(expected)
    if len(a)!=len(e) or not all(math.isfinite(x) for x in a) or not all(math.isfinite(x) for x in e):
        raise ValueError("non-finite or unequal metric shape")
    delta=[x-y for x,y in zip(a,e,strict=True)]
    numerator=math.fsum(x*x for x in delta)
    denominator=math.fsum(y*y for y in e)
    return dict(words=len(a),different_words=sum(x!=y for x,y in zip(
        struct.iter_unpack("<I",actual),struct.iter_unpack("<I",expected),strict=True)),
        max_abs=max(map(abs,delta)),rmse=math.sqrt(numerator/len(a)),
        rel_l2=math.sqrt(numerator/denominator) if denominator else (0 if not numerator else None))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("capture",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--ggml-headers",type=Path,required=True)
    cli.add_argument("--cpu-libs",type=Path,required=True)
    cli.add_argument("--capture-pins",type=Path)
    a=cli.parse_args()
    capture=a.capture.resolve()
    out=a.output.resolve()
    marker=(capture/"complete").read_bytes()
    tag,count,last=marker.decode("ascii").split()
    count=int(count)
    layers=[l for l in range(40) if l%4!=3][:count]
    if tag!="GDN46E1" or count not in (3,30) or layers[-1]!=int(last):
        raise ValueError("capture completion")
    files={f"l{il:02d}.gdn" for il in layers}
    if {p.name for p in capture.glob("*.gdn")}!=files:
        raise ValueError("capture coverage")
    pins=json.loads(a.capture_pins.read_bytes()) if a.capture_pins else None
    if pins is not None and (set(pins)!=files|{"complete"} or pins["complete"]!=digest(marker)):
        raise ValueError("external capture pins")
    cat=json.loads(read_pin(INDEX,INDEX_PIN))
    by_layer={entry["layer"]:entry for entry in cat["layers"]}
    model=a.model.resolve()
    if model.stat().st_size!=cat["model_bytes"]: raise ValueError("model bytes")
    out.mkdir()
    index=[]
    jobs=[]
    with model.open("rb") as model_file:
        for layer in layers:
            name=f"l{layer:02d}"
            src=capture/(name+".gdn")
            blob=src.read_bytes()
            assert len(blob)==HEADER.size+sum(EXTENTS.values())
            assert HEADER.unpack_from(blob)==(b"GDN46E1\0",layer,1,2048,24576,524288)
            if pins is not None and digest(blob)!=pins[src.name]: raise ValueError(src.name)
            folder=out/name
            folder.mkdir()
            roles={}
            i=HEADER.size
            for role,n in EXTENTS.items():
                body=blob[i:i+n]
                (folder/(role+".bin")).write_bytes(body)
                roles[role]=digest(body)
                i+=n
            x=array("f"); r=array("f"); s=array("f")
            for arr,role in ((x,"x"),(r,"r"),(s,"s")):
                arr.frombytes((folder/(role+".bin")).read_bytes())
                if not all(math.isfinite(v) for v in arr): raise ValueError("nonfinite captured "+role)
            inputs={role:sum(v!=0 for v in arr) for role,arr in (("x",x),("r",r),("s",s))}
            formats={}
            hashes={}
            for role,suffix in TENSORS.items():
                desc=by_layer[layer][suffix]
                model_file.seek(desc["offset"])
                data=model_file.read(desc["size"])
                if len(data)!=desc["size"] or digest(data)!=desc["sha256"]: raise ValueError("raw GGUF tensor "+suffix)
                (folder/(role+".bin")).write_bytes(data)
                hashes[role]=desc["sha256"]
                formats[role]=desc["format"]
            if formats["qkvz"] not in ("Q4_K","Q5_K","IQ4_XS") or formats["out"] not in ("Q4_K","Q5_K","Q6_K","IQ4_XS"):
                raise ValueError("projection format")
            jobs.append([str(folder),formats["qkvz"],formats["out"]])
            index.append(dict(layer=layer,capture_sha256=digest(blob),roles_sha256=roles,weight_sha256=hashes,
                              front=formats["qkvz"],out=formats["out"],nonzero_input_words=inputs))
    src=a.ggml_headers.resolve()
    libs=a.cpu_libs.resolve()
    for name,pin in (("libggml-base.so.1","f0e8baf765b65ce8256a825df8b6b363076a9a3c6109bd30c67ed458aa4f9baf"),
                     ("libggml-cpu.so.1","79caa58cc3bba27f06ad9836130697fe0d9702482b28b5fd6b86e37f876a0cdc")):
        read_pin(libs/name,pin)
    env={**os.environ,"OMP_NUM_THREADS":"4","OMP_DYNAMIC":"FALSE","LD_LIBRARY_PATH":str(libs)}
    exe=out/"gdn_cpu_ref"
    cmd=[os.environ.get("CXX","g++"),"-std=c++17","-O3","-Wall","-Wextra","-Werror","-ffp-contract=off",
         str(H/"reference.cpp"),"-I"+str(src),"-L"+str(libs),"-l:libggml-cpu.so.1","-l:libggml-base.so.1","-o",str(exe)]
    with (out/"cpu.log").open("xb") as log:
        for call in [cmd]+[[str(exe),*job] for job in jobs]:
            proc=subprocess.run(call,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=420)
            if proc.returncode:
                print((out/"cpu.log").read_text(errors="replace"))
                raise SystemExit(proc.returncode)
    passed=True
    for case in index:
        p=out/f"l{case['layer']:02d}"
        metrics={}
        for role,(rel,absolute) in GATES.items():
            actual=(p/(role+".bin")).read_bytes()
            expected=(p/("cpu-"+role+".bin")).read_bytes()
            m=metric(actual,expected)
            ok=m["max_abs"]<=absolute and (m["rel_l2"]<=rel if m["rel_l2"] is not None else False)
            passed=passed and ok
            metrics[role]=dict(**m,passed=ok,reference_sha256=digest(expected))
        case["metrics"]=metrics
    report=dict(passed=passed,mode="isolated-original-GGML-CPU-4T-same-input",
                capture_externally_pinned=pins is not None,model_index_sha256=INDEX_PIN,thresholds=GATES,layers=index)
    (out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print(json.dumps(dict(passed=passed,layers=len(index),max_relative={r:max((c["metrics"][r]["rel_l2"] or 0) for c in index) for r in GATES})))
    return 0 if passed else 1

if __name__=="__main__": raise SystemExit(main())
