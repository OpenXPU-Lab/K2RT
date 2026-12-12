"""Build shape specializations and a fixed-residency KL1 command stream without executing hardware."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from compiler.v02 import Compiler
from examples.model_v02.gguf import sha256_file
from examples.model_v02.model import Checkpoint, build_graph
from .lower import compile_sequence, export, check


def compile_model(path, expected, tokens, count, out, budgets, capacity, *, last_row=False):
    check(sha256_file(path)==expected, "GGUF identity mismatch")
    cp = Checkpoint(path)
    cfg = cp.config
    check(tokens and all(type(tok) is int and 0 <= tok < cfg.vocab for tok in tokens), "invalid token")
    check(type(count) is int and type(capacity) is int and 0 < count <= capacity and
          len(tokens)<=28 and len(tokens)+count-1<=capacity<=min(cfg.context,131072), "invalid request length")
    interface = build_graph(cp, expose_layers=True)
    engine = Compiler()
    plans = []
    past = 0
    for width in [len(tokens)]+[1]*(count-1):
        bindings = dict(token_ids=np.zeros(width,dtype=np.int32),
                        position_ids=np.arange(past,past+width,dtype=np.int32))
        for i in range(cfg.layers):
            for kind in "kv":
                bindings[kind+str(i)] = np.empty((past,cfg.kv_heads,cfg.head_dim),np.float32)
        plans.append(engine.compile(interface.graph, bindings))
        past += width
    steps, arenas, deployment = compile_sequence(cp,interface,plans,capacity,budgets,last_row=last_row)
    check(sha256_file(path)==expected, "GGUF changed while planning")
    manifest = export(out, cp, steps, arenas, deployment, expected)
    print("KL1 offline plan", deployment, "arena bytes", arenas, flush=True)
    for step in manifest["steps"]:
        print(step["symbols"],step["covered"],sum(step["launch_counts"].values()),step["handoffs"],flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("weights",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--tokens",type=int,nargs="+")
    cli.add_argument("--new",type=int,default=6)
    cli.add_argument("--last-row",action="store_true",help="Expose only the final vocabulary row of each call")
    cli.add_argument("--capacity",type=int,default=256)
    cli.add_argument("--budgets",type=int,nargs=2,default=(1800<<20,1800<<20))
    args = cli.parse_args()
    fixture = Path(__file__).resolve().parents[2]/"examples/model_v02/minicpm_fixture.json"
    prompt = args.tokens or json.loads(fixture.read_bytes())["prompt"]
    compile_model(args.weights,args.sha256,prompt,args.new,args.out,args.budgets,args.capacity,last_row=args.last_row)
