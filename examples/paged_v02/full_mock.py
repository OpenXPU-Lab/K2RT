"""Run an entire frozen Transformer prompt in two capacity-limited host address spaces."""
import json
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np

from compiler.v02 import Compiler, MockExecutor, execute_cpu
from examples.model_v02.gguf import sha256_file
from examples.model_v02.model import Checkpoint,build_graph
from runtime.scheduler.chain import DomainBudget,HostLink,HostIO


def run(path,identity,out):
    if sha256_file(path)!=identity:raise ValueError("model identity")
    checkpoint=Checkpoint(path)
    graph=build_graph(checkpoint)
    c=checkpoint.config
    prompt=json.loads((Path(__file__).resolve().parents[1]/"model_v02/minicpm_fixture.json").read_bytes())["prompt"]
    ids=np.array(prompt,dtype=np.int32)
    x={"token_ids":ids,"position_ids":np.arange(len(ids),dtype=np.int32)}
    empty=np.empty((0,c.kv_heads,c.head_dim),dtype=np.float32)
    for i in range(c.layers):
        x["k"+str(i)]=empty
        x["v"+str(i)]=empty
    plan=Compiler().compile(graph.graph,x,fuse=True)
    cpu=execute_cpu(plan,x)
    # Enumerate cuts at model layer boundaries; neither domain fits all weights.
    boundaries=[]
    for i,cmd in enumerate(plan.commands):
        if i>0 and any(n.name.endswith(".attn_norm") for n in cmd.nodes):
            boundaries.append(i)
    if len(boundaries)<c.layers-1:raise ValueError("could not identify all block boundaries")
    budgets=(DomainBudget(1800<<20,reserved=32<<20),)*2
    config=dict(host_link=HostLink(1<<20,1570000000,1570000000,1000),
                host_io=HostIO(1800000000,1800000000,1000),cut_candidates=tuple(boundaries))
    out.mkdir(parents=True,exist_ok=False)
    observed=[]
    with MockExecutor(plan,budgets,**config) as instance:
        assignment=instance.deployment.report()
        if len(set(instance.deployment.domains))!=2:raise ValueError("incomplete model partition")
        for repetition in range(2):
            replay=instance.run(x)
            for key,a in replay.outputs.items():
                if not np.array_equal(a,cpu.outputs[key]):raise ValueError("different output: "+key)
            logits=replay.outputs[graph.output].astype("<f4",copy=False)
            if not np.isfinite(logits).all():raise ValueError("nonfinite logits")
            observed.append(dict(repetition=repetition,metrics=replay.metrics,
                                 tensors=len(replay.outputs),logits_shape=list(logits.shape),
                                 logits_sha256=sha256(logits.tobytes()).hexdigest(),last_top1=int(logits[-1].argmax())))
    logits[-1].tofile(out/"last-logits.f32")
    result=dict(provider="two heap-backed, owner-thread-bound PD mocks",weight_sha256=identity,layers=c.layers,
                requests="two calls of the same full prefill after placement, without retained KV across calls",
                budget_bytes_per_domain=budgets[0].capacity,boundary_candidates=len(boundaries),
                actual_device_runs=0,placement=assignment,cpu_reference_sha256=sha256(cpu.outputs[graph.output].tobytes()).hexdigest(),
                runs=observed)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
