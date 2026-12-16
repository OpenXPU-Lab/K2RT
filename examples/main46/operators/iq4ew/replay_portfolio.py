"""Replay both calibrated component paths with typed, non-device sample views."""
from argparse import ArgumentParser
import json

from compiler import portfolio
from compiler.v04 import commands as cmd
import routes


def fixture(k,n,key,document):
    row=document["shapes"][key]
    ports={}
    caps={}
    names={
        "A":("x","w","s","d","q","gain","p","y"),
        "B":("x","w","m","q","gain","y"),
    }
    for i,(name,(size,layout)) in enumerate(routes.all_ports(k,n).items(),1):
        ports[name]=routes.Port(cmd.View(0,i,256,size),layout,row["planes"].get(name,""))
        caps[0,i]=size+512
    return {arm:{name:ports[name] for name in variants} for arm,variants in names.items()},caps


def run(proof=None):
    evidence=routes.evidence(proof)
    output={}
    for (k,n),key in routes.SHAPES.items():
        views,caps=fixture(k,n,key,evidence)
        registry=portfolio.Registry()
        op,hardware,peak=routes.register(registry,k,n,evidence["shapes"][key]["weight_sha256"],
                          routes.CONTRACT,views,caps,evidence["images"],evidence["hardware"],enabled=True,
                          proof=proof)
        request=(op,),routes.SOURCE,routes.TARGET
        aw=portfolio.Limits(hardware,routes.CAPABILITIES["A"],frozenset({routes.CONTRACT}),peak)
        bw=portfolio.Limits(hardware,routes.CAPABILITIES["A"]|routes.CAPABILITIES["B"],
                            frozenset({routes.CONTRACT}),peak)
        a=registry.choose(*request,aw)
        b=registry.choose(*request,bw)
        if a.recipes!=(routes.RECIPES["A"],) or b.recipes!=(routes.RECIPES["B"],):
            raise ValueError("component result")
        sequence,=b.invoke()
        output[key]=dict(fallback=a.record(),selected=b.record(),shape=[k,n],
                         symbols=[c.kernel.symbol for c in sequence if isinstance(c,cmd.Launch)],
                         counts=[len(sequence)-1,1],
                         samples_ns={arm:tuple(p[arm.lower()+"_core"] for p in evidence["shapes"][key]["pairs"])
                                     for arm in ("A","B")})
    return output


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--evidence")
    args=cli.parse_args()
    print(json.dumps(run(args.evidence),indent=2))
