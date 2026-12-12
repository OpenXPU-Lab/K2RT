"""Build the long-context code-review input from a pinned, real llama.cpp tree."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

REV="792fcf4e7501972b595d3aeeb85153f9926f6aef"
PATHS=("docs/","examples/","ggml/src/","src/llama-")
SKIP=("ggml-quants.c","ggml-common.h","ggml-sycl","ggml-cuda","ggml-metal","test-backend")


def build(repo,output):
    def git(*args):
        return subprocess.check_output(["git","-C",repo,*args])
    raw=git("ls-tree","-r","-z",REV)
    names={}
    for line in raw.split(b"\0"):
        if line:
            meta,name=line.split(b"\t",1)
            if meta.startswith(b"100644 blob "):
                names[name.decode("utf-8")]=meta.split()[2].decode()
    license_data=git("cat-file","blob",names["LICENSE"])
    if b"Permission is hereby granted" not in license_data:
        raise ValueError("unrecognized source license")
    def rank(name):
        return (0 if name.startswith("docs/") else 1 if name.endswith("README.md") else 2,name)
    paths=sorted((name for name in names if name.startswith(PATHS) and
                  (name.endswith(".md") or (name.startswith(("ggml/src/","src/llama-")) and
                                             name.endswith((".c",".cpp",".h")))) and
                  not any(s in name for s in SKIP)),key=rank)
    text=bytearray(b"Review the following llama.cpp documentation and implementation. "
                   b"Using the material below, explain how tensors are allocated and how execution is dispatched.\n")
    selected=[]
    used=set()
    for name in paths:
        blob=names[name]
        if blob in used: continue
        data=git("cat-file","blob",blob)
        if len(data)>220_000 or len(data)<180 or b"\x00" in data: continue
        try: data.decode("utf-8")
        except UnicodeDecodeError: continue
        text.extend(("\n\n--- "+name+" ---\n").encode())
        start=len(text)
        text.extend(data)
        selected.append(dict(path=name,git_blob=blob,start=start,end=len(text),sha256=sha256(data).hexdigest()))
        used.add(blob)
        if len(text)>=1_800_000:break
    if len(text)<1_500_000:
        raise ValueError("insufficient distinct original files")
    output.mkdir(parents=True,exist_ok=False)
    (output/"LICENSE").write_bytes(license_data)
    (output/"llama-code-review.txt").write_bytes(text)
    info=dict(commit=REV,license_blob=names["LICENSE"],bytes=len(text),sha256=sha256(text).hexdigest(),
              files=selected,token_count=None)
    (output/"source.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(len(selected),"distinct source files",len(text),"bytes",info["sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path); p.add_argument("output",type=Path)
    a=p.parse_args()
    build(a.repo,a.output)
