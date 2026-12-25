"""Stage only the tested ELF files, loader, verifier and API. Never open the SDK here."""
from pathlib import Path
from hashlib import sha256
import json,sys
from verify_full import verify,check
here=Path(__file__).resolve().parent
p,run,install,dest=map(Path,sys.argv[1:])
def read(f):return json.loads(f.read_bytes())
def digest(f):return sha256(f.read_bytes()).hexdigest()
sdk=p/"f2/sdk"
files={"pa-audit":sdk/"pa-audit","libk2rt_pa.so":sdk/"libk2rt_pa.so","bonsai":run/"build/bin/bonsai",
       "verify_full.py":here/"verify_full.py","profile.py":here/"profile.py","full.h":here/"full.h",
       "README.md":here/"PROFILE.md"}
profile={name:digest(path) for name,path in files.items()}
check(profile["pa-audit"]=="56dc5eb18b44f4f875dce9b2ab1414db60a07a222f8672f41828848eae000b8d" and
      profile["libk2rt_pa.so"]=="18f4f18d5fdd8a2aee73dc4c0f162e4d35e6c7860e87e1ec50205c02cdaf3b34","SDK harness")
check(profile["bonsai"]==read(run/"built.json")["file"]["sha256"],"executable identity")
r=read(run.with_suffix(".log"))
check(r["status"]=="pass" and r["safe"] and r["counts"]==[144,0] and
      r["manifest"]["sha256"]==digest(run.with_suffix(".json")),"window status")
manifest=read(run.with_suffix(".json"))
check(all(manifest["control"][n]==profile[n] for n in ("pa-audit","libk2rt_pa.so") if n in manifest["control"])
      and "libk2rt_pa.so" in manifest["control"],"window library")
check(verify(run,True)["owner"]["submissions"]==144,"partial run")
check(verify(run.parent/"packed-audit-01",False)["owner"]["submissions"]==0,"audit")
owner=digest(install/"libk2rt.so")
check(owner==digest(sdk/"libk2rt.so")=="20ff8ec60ea1db061b2557c625f04de121d4c5751636e34766a49c469240b59b","owner")
pins={Path(i["path"]).name:i["sha256"] for i in manifest["pins"]}
cfg=dict(profile=profile,k2rt={"libk2rt.so":owner},xre={"libxpurt.so.1":pins["libxpurt.so.1"]},
         cpu={n+".0":pins[n] for n in ("libllama.so","libggml.so","libggml-cpu.so","libggml-base.so")},
         model=pins["Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"],prompt=pins["prompt.txt"],
         run=run.name,manifest_sha256=r["manifest"]["sha256"])
check(cfg["xre"]["libxpurt.so.1"]=="9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0","XRE")
dest.mkdir()
for name,src in files.items():
    target=dest/name
    target.write_bytes(src.read_bytes())
    if name in ("bonsai","pa-audit","profile.py"):target.chmod(0o755)
    check(digest(target)==profile[name],"staging")
(dest/"profile.json").write_text(json.dumps(cfg,indent=2)+"\n")
print(json.dumps(cfg,indent=2))
