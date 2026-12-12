"""Rebuild the SD1.5 application adapter from pinned original archives."""
import argparse
from hashlib import sha256
from pathlib import Path
import tarfile

ARCHIVES = {
    "unet": ("sd15-w53.tar.gz","W53-postA-remeasure/trajectory/"),
    "vae": ("sd15-vae-reference-and-dashboard.tar.gz","kunlun-diffusion-optim-20261109/W6/vae-device/"),
}
ARCHIVE_SHA = {
    "unet": "064e809a1730bb1f6f00a1b7043c35738ac83e5442e92ae9e645c3b877682f0e",
    "vae": "436a2732a4858759f03e48651a715f850af3598bb3821b934abf7ffb3e2f5495",
}
PINS = {
    "unet/unet.cpp": "cbb53c0e43fbc93e67838e06ed5951ec85fb777b36f62ccb6c9323ac366f342d",
    "vae/unet.cpp": "60f676f0664fa5720af2b6301cf7c5b69e91bda8fd3f8e3787a0c60b7d2ac9a5",
    "unet/trajectory.cpp": "8515731912cc9427a51ff71d94a2ed7445aa3aec66f53537319d86f25c211044",
    "unet/pipeline.py": "85953771c6a09912017e434789696ad312af10f82709c2f92d9093e1d45704fc",
    "vae/vae.cpp": "a22dde6689ab9be65bbabe4fbfabc7eab927c270eb88b1ade5f6f680eb62003e",
}

def replace_once(s,old,new):
    if s.count(old)!=1:
        raise ValueError("missing or ambiguous import site")
    return s.replace(old,new)

def read_sources(archives):
    files={}
    for name,(archive,prefix) in ARCHIVES.items():
        if sha256((archives/archive).read_bytes()).hexdigest()!=ARCHIVE_SHA[name]:
            raise ValueError("unsupported archive "+archive)
        with tarfile.open(archives/archive) as tar:
            for member in tar:
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                leaf=member.name[len(prefix):]
                if "/" in leaf or "\\" in leaf:
                    continue
                if Path(leaf).suffix not in (".cpp",".h",".py") and (name,leaf)!=("unet","tokenizer.json"):
                    continue
                key=name+"/"+leaf
                limit=4<<20 if key=="unet/tokenizer.json" else 2<<20
                if key in files or member.size>limit:
                    raise ValueError(key)
                files[key]=tar.extractfile(member).read()
    for key,want in PINS.items():
        if sha256(files[key]).hexdigest()!=want:
            raise ValueError("unsupported source "+key)
    return files

def install_device_sampler(s):
    s=replace_once(s,"struct Step {",'#include "device_sampler.h"\nstruct Step {')
    s=replace_once(s,"latent(count),xnorm(count),eps(2*count)","latent(count)")
    s=replace_once(s,"    auto hot=Clock::now();","    DeviceSampler sampler(e.s,latent);\n    auto hot=Clock::now();")
    start=s.index("        for(size_t j=0;j<count;++j)xnorm")
    end=s.index("        double transfers=",start)
    s=s[:start]+"        sampler.normalize(s.inv,x.ptr());\n        check(xpu_wait(),\"input wait\");\n"+s[end:]
    start=s.index("        check(xpu_memcpy(eps.data()")
    end=s.index("        double update=",start)
    s=s[:start]+"""        sampler.update(y.ptr(),s.sigma,s.next-s.sigma);
        sampler.read(latent);
        transfers+=ms(dt);
        auto et=Clock::now();
        double sumsq=0;float peak=0;
        for(float n:latent){
            if(!std::isfinite(n))throw std::runtime_error("Euler nonfinite");
            sumsq+=double(n)*n;peak=std::max(peak,std::abs(n));
        }
"""+s[end:]
    return replace_once(s,'    std::printf("trajectory_ms=', '    sampler.report();\n    std::printf("trajectory_ms=')

def import_tree(archives,output,device_sampler=False):
    files=read_sources(archives)
    output.mkdir(exist_ok=False,parents=True)
    for key,original in files.items():
        data=original
        if key in ("unet/unet.cpp","vae/unet.cpp"):
            s=data.decode()
            start=s.index("struct Arena {")
            end=s.index("} scratch;",start)+len("} scratch;")
            data=(s[:start]+'#include "arena_adapter.h"'+s[end:]).encode()
        if key=="unet/pipeline.py":
            s=replace_once(data.decode(),'[vae_dir/"vae",vae_dir/"ref",checkpoint,out,',
                '[args.unet.resolve().with_name("k2rt-sd-vae"),vae_dir/"ref",checkpoint,out,')
            data=s.encode()
        if key=="unet/launch.py":
            data=replace_once(data.decode(),'root/"image20"','root/"k2rt-sd-unet"').encode()
        if key=="unet/trajectory.cpp" and device_sampler:
            data=install_device_sampler(data.decode()).encode()
        dest=output/key
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
    return files

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device-sampler",action="store_true")
    a=p.parse_args()
    for key,data in sorted(import_tree(a.archives,a.output,a.device_sampler).items()):
        print(sha256(data).hexdigest(),key)
