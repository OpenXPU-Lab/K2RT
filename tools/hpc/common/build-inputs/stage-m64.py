# SPDX-License-Identifier: MIT
"""Only build an offline copy of a pinned, previously repaired set of kernels."""
from pathlib import Path
import argparse,hashlib,shutil
here=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def require(test,what):
    if not test:raise ValueError(str(what))
name='kunlun-pp-flash-attn'
new='949a1daaf30158a874a9bb6a84ac6abc649b4d4ac6fa32e7f454a87561bb2ae5'
def pins():
    f=here/'fixed.sha256'
    require(sha(f.read_bytes())=='e6904473a53d277df1418351da1363d99c61981d141d6ff72c8b1d90233d6eb7',f)
    p={k:h for h,k in [s.split() for s in f.read_text().splitlines()]}
    require(len(p)==374 and all(Path(k).name==k for k in p),'inventory')
    return p
def check(root,p):
    require(root.is_dir() and not root.is_symlink(),root)
    require(set(x.name for x in root.iterdir())==set(p),'inventory')
    for file,h in p.items():
        q=root/file
        require(q.is_file() and not q.is_symlink() and sha(q.read_bytes())==h,q)
def stage(root,compiled,dst):
    old=pins()
    check(root,old)
    require(not dst.exists() and not dst.is_symlink(),dst)
    require(root.resolve() not in dst.resolve().parents,'do not write in source')
    require(compiled.resolve() not in dst.resolve().parents,'do not write in compiled')
    f=compiled/(name+'.bin')
    require(not f.is_symlink() and f.is_file(),f)
    data=f.read_bytes()
    require(sha(data)==new,'raw kernel')
    entry=name+'.entry'
    require(sha((compiled/entry).read_bytes())==old[entry],'entry')
    loaded=data+bytes((-len(data))%256+256)
    require(len(loaded)<=16384 and sha(loaded)=='4fa22f6bb69c58c0f6404e394b50f6c3df0d754e1bef792652b5fa763ea20f4e','padding')
    dst.mkdir()
    for file in old:
        if file==name+'.bin':(dst/file).write_bytes(data)
        else:shutil.copyfile(root/file,dst/file)
    check(dst,{**old,name+'.bin':new})
    print('verified 373 unchanged, one replacement, raw',len(data),'loader',len(loaded))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('fixed','compiled','new'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    stage(a.fixed,a.compiled,a.new)
