"""Build the machine fixture from a verified resident package and the tested HAL."""
from pathlib import Path
import shutil
import sys
import tarfile

from replay import digest, verify, require

here=Path(__file__).resolve().parent
old,build,archives,dest=map(Path,sys.argv[1:])
require(digest(old/"SHA256SUMS")=="b882f9a7b99c83b25951f4b72f997b8c843ab3953071fe63b0c1cf25aaaa7f80",
        "resident package")
verify(build,"mock",build)
dest.mkdir(parents=True)


def stage(src,name):
    p=dest/name
    p.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,p)


for line in (old/"SHA256SUMS").read_text().splitlines():
    sha,name=line.split()
    require(digest(old/name)==sha,name)
    if name!="window.sh":
        stage(old/name,name)
for name in ("ffn.vmfb","table.bin","libk2rt_iree_ffn.so"):
    stage(build/name,name)
for name in ("run.py","replay.py"):
    stage(here/name,"compiler/iree_platform/"+name)
stage(here/"window.sh","window.sh")
for arc,sha,folder,names in (
    ("iree-v3.12.0.tar.gz","50bf14dea99f6e0647a4f169580e125dfd053a420f45950d1681576b5c5716b4",
     "iree-3.12.0",["LICENSE"]),
    ("flatcc-9362cd0.tar.gz","f77f842e996f5bbfa25305a7b38b40d1325fb44154f2bf9880c58356ece92c62",
     "flatcc-9362cd00f0007d8cbee7bff86e90fb4b6b227ff3",["LICENSE","NOTICE"])):
    require(digest(archives/arc)==sha,arc)
    with tarfile.open(archives/arc,"r:gz") as t:
        for name in names:
            path=dest/"licenses"/folder.split("-")[0]/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(t.extractfile(folder+"/"+name).read())
lines=[digest(f)+"  "+f.relative_to(dest).as_posix()+"\n" for f in sorted(dest.rglob("*")) if f.is_file()]
(dest/"SHA256SUMS").write_bytes("".join(lines).encode())
print(digest(dest/"SHA256SUMS")," SHA256SUMS")
