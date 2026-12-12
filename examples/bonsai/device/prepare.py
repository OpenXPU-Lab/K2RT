"""Generate private bridge builds without changing the checked CPU runner or libraries."""
from pathlib import Path
import argparse, hashlib, shlex

arg=argparse.ArgumentParser(description=__doc__)
arg.add_argument("new",type=Path)
arg.add_argument("mode",choices=["capture","tensor"])
arg.add_argument("--tensor",type=Path)
a=arg.parse_args()
out=a.new.resolve()
out.mkdir()
here=Path(__file__).resolve().parent
src=here.parent/"long"
def read(name,pin):
    data=(src/name).read_bytes()
    if not hashlib.sha256(data).hexdigest().startswith(pin):
        raise ValueError("unexpected CPU source "+name)
    return data.decode()
def sub(data,mark,replacement):
    if data.count(mark)!=1: raise ValueError(mark)
    return data.replace(mark,replacement)

bridge=read("bridge.hpp","19f4c6eb")
driver=read("run.cpp","de2fcb6b")
script=read("cpu-build.sh","c095972e")
bridge=sub(bridge,"namespace bonsai {", '#include "' + a.mode + '.hpp"\nnamespace bonsai {')
bridge=sub(bridge,"    std::string failure;","    std::string failure;\n    Hook hook;")
bridge=sub(bridge,"            words+=width;\n        }",
    """            words+=width;
        }
        hook.apply(table,start,count,layer-1,q,op,traits->from_float);""")
driver=sub(driver,"    Bridge bridge(cap);","    Bridge bridge(cap);\n    bridge.hook.init(dir);")
driver=sub(driver,"        previous=std::move(logits);\n    }",
           "        previous=std::move(logits);\n    }\n    bridge.hook.finish();")
if a.mode=="tensor":
    if not a.tensor: raise ValueError("supply resident library directory")
    tensor=shlex.quote(str(a.tensor.resolve()))
    driver=sub(driver,'route=="cpu"','route=="tensor"')
    script=sub(script,'-lggml-cpu -o',f'-lggml-cpu -L{tensor} -Wl,-rpath-link,{tensor} -lk2rt_tensor -o')
    script=sub(script,'LD_LIBRARY_PATH="$bin"',f'LD_LIBRARY_PATH="$bin":{tensor}')
script=sub(script,'g++ -O3', 'g++ -O3 -I'+shlex.quote(str(src))+' -I'+shlex.quote(str(here))+
           ' -I'+shlex.quote(str(here.parents[2]/"include")))
script=sub(script,'"$here/../../../runtime/kv_cache/paged.hpp"',shlex.quote(str(here.parents[2]/"runtime/kv_cache/paged.hpp")))
(out/"bridge.hpp").write_text(bridge)
(out/"run.cpp").write_text(driver)
(out/"build.sh").write_text(script)
