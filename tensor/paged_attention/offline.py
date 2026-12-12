"""Offline build only. No vendor runtime, network, device or release tree access."""
import argparse
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("action",choices=["kernel","check","host","full","tile","loader"])
a=p.parse_args()
if not a.name.isalnum():p.error("invalid run name")
here=Path(__file__).resolve().parent
src=here.parents[1]
work=src.parent
out=work/"evidence/paged_attention"/a.name
paths=[(src,"/src"),(work/"evidence/device/bonsai-capture-16-01/outputs","/capture")]
if a.action=="loader":
    paths.extend([(out.parent/"profile","/app"),
                  (Path(os.environ["K2RT_SDK_ROOT"]).resolve(strict=True)/"xre","/xre"),
                  (work/"evidence/integration/integrated3/install","/rootlib")])
if a.action in ("kernel","tile"):
    paths.append((Path(os.environ["K2RT_XTDK_ARCHIVE"]).resolve(strict=True),"/pkg"))
if a.action=="full":
    paths.extend([(Path(os.environ["K2RT_GGML_SOURCE"]).resolve(strict=True)/name,"/headers/"+name) for name in ("include","ggml/include")])
if a.action in ("host","full"):
    paths.extend([(Path(os.environ["K2RT_SDK_ROOT"]).resolve(strict=True),"/sdk"),
                  (work/"evidence/integration/integrated2/install","/runtime"),
                  (out.parent/"k1","/kernel"),(out.parent/"a1","/replay")])
if a.action in ("check","tile"):
    paths.append((out.parent/"a1","/replay"))
out.mkdir(parents=True,exist_ok=False)
cmd=["docker","run","--rm","--pull","never","--network","none","--cap-drop","ALL","--security-opt","no-new-privileges",
     "--read-only","--tmpfs","/tmp:exec,size=3g","-e","PYTHONDONTWRITEBYTECODE=1"]
for path,mount in paths+[(out,"/out")]:
    cmd+=["--mount",f"type=bind,src={path},dst={mount}"+("" if path==out else ",readonly")]
cmd+=["-w","/src/tensor/paged_attention","k2rt-language-jammy:20261211","bash",a.action+".sh"]
log=out/"build.log"
with log.open("wb") as f:
    r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
print(log.read_text(errors="replace")[-3000:])
(out/"status").write_text(str(r.returncode)+"\n")
raise SystemExit(r.returncode)
