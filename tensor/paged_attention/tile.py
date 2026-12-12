"""Derive an offline-only six-head KL1 candidate from the frozen pair kernel."""
from pathlib import Path
from hashlib import sha256
import sys
base=Path(__file__).resolve().parent
out=Path(sys.argv[1])
src=(base/"attention.xpu").read_bytes()
if sha256(src).hexdigest()!="e2b78239a4cfb1f190bbac130cfd205274dc89f96727586644eb597104fb51bd":
    raise ValueError("kernel identity")
s=src.decode()
def replace(old,new,expected=1):
    global s
    if s.count(old)!=expected:raise ValueError(old)
    s=s.replace(old,new)
replace("k2rt_paged_q8","k2rt_paged_six")
replace("q[144]","q[432]")
replace("[512]","[1536]",2)
replace("i<512","i<1536",2)
replace("!pairs || pairs>4","pairs!=3")
replace("for(unsigned a=0;a<pairs;++a,++task)","for(unsigned a=0;a<1;++a,++task)")
replace("16+144*task","16+432*task")
replace("[2]={0.f,0.f}","[6]={0.f}",4)
replace("b<2","b<6",3)
replace("query=q+b*68","query=q+b*68+(b>>1)*8")
replace("output+task*512","output+task*1536")
(out/"attention.xpu").write_text(s)
(out/"kernel.sh").write_text((base/"kernel.sh").read_text().replace("k2rt_paged_q8","k2rt_paged_six"))
for name in ("emulate.cpp","check.cpp"):
    data=(base/name).read_text().replace("k2rt_paged_q8","k2rt_paged_six")
    if name=="check.cpp":
        # The one-group/two-head synthetic case is out of profile.
        data=data[:data.index("    // Uniform Q/K")]+data[data.index("    double exp_error"):]
    (out/name).write_text(data)
