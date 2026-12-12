"""Produce the audited probability trace or explicit two-mask device graph from the initial fixture."""
from hashlib import sha256
from pathlib import Path
import argparse

ORIGINAL="6378668f4eaf1327d74dcdf9a2413986d7527d97722c68f018ea112bf71a2273"

def render(src,mode):
    if sha256(src).hexdigest()!=ORIGINAL or mode not in ("trace","strict"):
        raise ValueError("original KV provider or mode")
    code=src.decode()
    def sub(old,new):
        nonlocal code
        if code.count(old)!=1:raise ValueError(old)
        code=code.replace(old,new)
    # Keep the unchanged numerical gate and preserve the first failing row before testing it.
    sub('for(size_t j=len;j<n;++j) require(p[j]==0,"causal leak");','''for(size_t j=len;j<n;++j) {
                    if(p[j]!=0.f) {
                        std::fprintf(stderr,"KV_CAUSAL group=%zu row=%zu col=%zu valid=%zu raw=%a p=%a score=%a sum=%.12g\\n",
                                     head,i,j,len,double(host[P].at(i*n+j)),double(p[j]),double(s[j]),prob);
                        require(false,"causal leak");
                    }
                }''')
    if mode=="trace":return code
    sub("MASKED,P,PV,TOTAL","MASKED,P,VALID,CAUSAL,PV,TOTAL")
    sub("upload(K); upload(V); upload(MASK);","upload(K); upload(V); upload(MASK); upload(VALID);")
    sub("{K2RT_TENSOR_MM,0,ids[P],ids[V],ids[PV],0,0}",
        "{K2RT_TENSOR_MUL,0,ids[P],ids[VALID],ids[CAUSAL],0,0},\n            {K2RT_TENSOR_MM,0,ids[CAUSAL],ids[V],ids[PV],0,0}")
    sub("api.graph(ctx,ops,5)","api.graph(ctx,ops,6)")
    sub("download(SCALED); download(P); download(PV);","download(SCALED); download(P); download(CAUSAL); download(PV);")
    sub("s.nodes==5*graphs","s.nodes==6*graphs")
    sub("graphs*4*m*(2*n+d)","graphs*4*m*(3*n+d)")
    sub("auto active=[&]","std::fill(host[VALID].begin(),host[VALID].end(),0.f);\n            auto active=[&]")
    sub("if(len) std::fill_n","if(len) std::fill_n(host[VALID].data()+i*n,len,1.f);\n                if(len) std::fill_n")
    sub("*p=host[P].data()+i*n","*p=host[CAUSAL].data()+i*n")
    sub("double max=*std::max_element",'''if(i==0) {
                    double masked_mass=0; unsigned nonzero=0;
                    for(size_t j=len;j<n;++j) {
                        const float orig=host[P][i*n+j];
                        require(std::isfinite(orig) && orig>=0,"raw probability");
                        masked_mass+=orig; nonzero+=orig!=0.f;
                    }
                    std::fprintf(stderr,"KV_CAUSAL_RAW group=%zu page=%zu valid=%zu nonzero=%u mass=%.17g\\n",
                                 head,base,len,nonzero,masked_mass);
                }
                double max=*std::max_element''')
    return code

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path)
    p.add_argument("mode",choices=("trace","strict"));p.add_argument("new",type=Path)
    a=p.parse_args()
    with a.new.open("xb") as out:out.write(render(a.source.read_bytes(),a.mode).encode())
