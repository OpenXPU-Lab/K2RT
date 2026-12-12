"""Deterministic, private evidence snapshot for CPU-only replay. No launch permission."""
from pathlib import Path
import sys,zipfile,json,subprocess
from fixture import EVIDENCE,BUILD,SRC,check,sha

def package(name):
    check(name.isalnum(),"label")
    dest=EVIDENCE/name
    dest.mkdir(exist_ok=False)
    rel=Path("evidence/grouped_iq")
    items=set()
    def add(f):
        check(f.is_file() and not f.is_symlink(),"regular files only")
        items.add(f.relative_to(BUILD))
    def group(folder):
        for f in folder.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:add(f)
    group(SRC/"tensor/grouped_iq")
    add(SRC/"tools/kl1/extract_image.py")
    for path in ["k5","gfxdata","gfxabi","fr2gfx","gfxmock","gl2c","fh2/private","fh2/generated",
                 "fh2/mock/iq2full-run","fh2/mock/iq2full-audit"]:
        group(EVIDENCE/path)
    for path in ["fh2/build.log","fh2/status","fh2/hashes.txt","gxelf/build.log","gxelf/gfx.asm","gxelf/p.asm",
                 "gl2t2/build.log","gl2t2/status","gl2t2/child.json","gl2t2/hook.json","install-boundary.json"]:
        add(EVIDENCE/path)
    for line in (EVIDENCE/"fh2/hashes.txt").read_text().splitlines():
        digest,path=line.split("  ")
        src=EVIDENCE/"fh2"/path[5:] if path.startswith("/out/") else SRC/path
        check(sha(src.read_bytes())==digest,path)
        add(src)
    files={p.as_posix():(BUILD/p).read_bytes() for p in sorted(items)}
    files["README-OFFLINE.md"]=files["src/tensor/grouped_iq/README-OFFLINE.md"]
    meta={"device_launch":"HOLD","private":True,"test_sdk_only":True,"sha256":{k:sha(v) for k,v in files.items()}}
    files["MANIFEST.json"]=(json.dumps(meta,indent=2,sort_keys=True)+"\n").encode()
    archive=dest/"IQ2-GFX-private-offline.zip"
    with zipfile.ZipFile(archive,"x") as z:
        for key,data in sorted(files.items()):
            info=zipfile.ZipInfo(key,(2026,12,11,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.create_system=3
            info.external_attr=0o100600<<16
            z.writestr(info,data)
    copy=dest/"snapshot"
    with zipfile.ZipFile(archive) as z:
        check(len(z.namelist())==len(files) and all(k in files and z.read(k)==files[k] for k in z.namelist()),"archive")
        z.extractall(copy)
    entry=copy/"src/tensor/grouped_iq"
    cmd=[sys.executable,"-BS",str(entry/"gfx_audit.py"),str(copy/rel/"fh2/mock/iq2full-run"),"run","check02","--receipt-only"]
    result=subprocess.check_output(cmd,cwd=copy,timeout=20)
    check(json.loads(result)["matching_words"]==16384,"private replay")
    summary=dict(archive=archive.name,sha256=sha(archive.read_bytes()),files=len(files),bytes=archive.stat().st_size,
                 restored_receipt_words=16384,device_launch="HOLD")
    (dest/"verified.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))

if __name__=="__main__":package(sys.argv[1])
