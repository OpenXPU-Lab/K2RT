"""Generate a separate, fixed 16 + 4 diagnostic. Does not change CPU sources."""
import argparse,hashlib,subprocess,shlex
from pathlib import Path
p=argparse.ArgumentParser()
for name in ("output","root","xre"):p.add_argument(name,type=Path)
p.add_argument("--object-only",action="store_true")
a=p.parse_args()
out,root,xre=[x.resolve() for x in (a.output,a.root,a.xre)]
out.mkdir()
src=root/"examples/bonsai/long"
here=root/"tensor/paged_attention"
def read(name,pin):
    data=(src/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=pin:raise ValueError(name)
    return data.decode()
def edit(data,old,new):
    if data.count(old)!=1:raise ValueError(old)
    return data.replace(old,new)
bridge=read("bridge.hpp","19f4c6eb67e834397df0331d85c948cf1c7fc54e9c67d1b7436eec8cd8b5e7ff")
bridge=edit(bridge,"namespace bonsai {",'#include "full_hook.hpp"\nnamespace bonsai {')
bridge=edit(bridge,"    std::string failure;","    std::string failure;\n    Hook hook;")
bridge=edit(bridge,"            words+=width;\n        }",
            "            words+=width;\n        }\n        hook.apply(table,start,count,layer-1,q,op,traits->from_float);")
# Retain both baselines in the CPU diagnostic, but hand the actual native
# reference to the device validator, then replace the graph PV with its result.
bridge=edit(bridge,"            std::memcpy(dest,result,sizeof(result));","")
driver=read("run.cpp","de2fcb6b87b61b374f23ad5718a90f332c0991500a81e7f6dec78665c53050d0")
driver=edit(driver,'device || native || route=="cpu"','route=="pa" && n==16 && gen==4 && cap==512 && chunk==8 && prefix==8')
driver=edit(driver,'    Bridge bridge(cap);','    Bridge bridge(cap);\n    bridge.hook.init();')
driver=edit(driver,"        previous=std::move(logits);\n    }","        previous=std::move(logits);\n    }\n    bridge.hook.finish();")
(out/"run.cpp").write_text(driver)
(out/"bridge.hpp").write_text(bridge)
if a.object_only:
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","-I"+str(src),"-I"+str(here),
                    "-I/headers/include","-I/headers/ggml/include","-c",str(out/"run.cpp"),"-o",str(out/"run.o")],check=True)
else:
    script=read("cpu-build.sh","c095972ec034e07e23f92e350a4d43dd25129248c3582268bf637612b05d9fd4")
    quote=lambda x:shlex.quote(str(x))
    script=edit(script,"g++ -O3",f"g++ -O3 -I{quote(src)} -I{quote(here)}")
    script=edit(script,'-lggml-cpu -o',f'-lggml-cpu -L{quote(root)} -Wl,-rpath-link,{quote(root)} -Wl,-rpath-link,{quote(xre)} -lk2rt_pa -o')
    script=edit(script,'"$here/../../../runtime/kv_cache/paged.hpp"',quote(root/"runtime/kv_cache/paged.hpp"))
    script=edit(script,'LD_LIBRARY_PATH="$bin"',f'LD_LIBRARY_PATH="$bin":{quote(root)}:{quote(xre)}')
    script=edit(script,"ggml-k200|libxpu","ggml-k200|libxpuapi")
    (out/"build.sh").write_text(script)
    subprocess.run(["/bin/bash",str(out/"build.sh"),str(out/"bin")],check=True)
