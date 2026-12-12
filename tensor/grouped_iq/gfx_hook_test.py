"""Compile in pinned offline toolchain. No runtime or device execution."""
import os
from pathlib import Path
import argparse
import subprocess

parser=argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("mode",choices=["capture","attach"])
parser.add_argument("--package", default="gl2b")
parser.add_argument("--kernel", default="k5")
parser.add_argument("--replay", default="gfxdata")
args=parser.parse_args()
if not all(x.isalnum() for x in (args.name,args.kernel,args.replay,args.package)):
    parser.error("run names must be alphanumeric")
src=Path(__file__).resolve().parents[2]
work=src.parent
root=work/"evidence/grouped_iq"
out=root/args.name
paths=[(src,"/src"),(root/args.package/"control","/control"),(root/"fh2/mock","/test-sdk")]
if args.mode=="kernel":
    paths.append((Path(os.environ["K2RT_XTDK_ARCHIVE"]).resolve(strict=True),"/pkg"))
else:
    paths.append((root/args.replay,"/replay"))
if args.mode=="host":
    paths.extend([(root/args.kernel,"/kernel"),(Path(os.environ["K2RT_SDK_ROOT"]).resolve(strict=True),"/sdk"),
                  (work/"evidence/integration/integrated2/install","/runtime")])
out.mkdir(parents=True,exist_ok=False)
cmd=["docker","run","--rm","--pull","never","--network","none","--cap-drop","ALL","--security-opt","no-new-privileges",
     "--read-only","--tmpfs","/tmp:exec,size=3g","-e","PYTHONDONTWRITEBYTECODE=1"]
if args.mode=="attach":
    paths.extend([(root/"fh2/generated","/harness"),(Path(os.environ["K2RT_XTCL_HEADERS"]).resolve(strict=True),"/header")])
    cmd+=["--tmpfs","/k2rt-mock-sdk/xre/so:exec,size=16m","-e","K2RT_SDK_ROOT=/k2rt-mock-sdk"]
for path,mount in paths+[(out,"/out")]:
    cmd+=["--mount",f"type=bind,src={path},dst={mount}"+("" if path==out else ",readonly")]
cmd+=["-w","/src/tensor/grouped_iq","k2rt-language-jammy:20261211","bash","gfx_hook.sh",args.mode]
with (out/"build.log").open("wb") as log:
    rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
(out/"status").write_text(str(rc)+"\n")
print((out/"build.log").read_text(errors="replace")[-2300:])
raise SystemExit(rc)
