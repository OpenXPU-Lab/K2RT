"""Differential whole-model replay across reordered and re-used request slots."""
from pathlib import Path
from hashlib import sha256
import ctypes as ct
import sys,json
import numpy as np
from compiler.v03.cohort import Cohort, Lane, ResidentBatch, check
from .replay import allocate, run_stream, verify_binding, view, coefficients, sha256_file

def main(out, panel=False):
    out.mkdir()
    graph=Path("/evidence/graph")
    pin="b0af8f729f48b2357faf6e411fcc4bca9e7b63f9daffa40e90e0d9d0551bbe6c"
    cohort=Cohort(graph,pin,2)
    lib=ct.CDLL("/tmp/mixed.so")
    for bad in [(Lane(1,4),Lane(1,2)),(Lane(2,2),),(Lane(0,-1),),(Lane(1,256),),(Lane(True,1),)]:
        try:cohort.emit(bad)
        except ValueError:continue
        raise RuntimeError("unsafe lane accepted")
    weights=Path("/weights.gguf")
    check(sha256_file(weights)==cohort.plan["weights_sha256"],"model pin")
    shapes={}
    if panel:
        for row in cohort.templates[1]:
            if row[2]=="k2rt_v03_gemv_q8":
                shapes[int(row[1]),int(row[3].split(":")[2])]=tuple(int(v[2:]) for v in row[-3:-1])
        check(len(shapes)==295,"incomplete panel repack")
    banks=allocate(dict(cohort.plan,arenas=cohort.arenas),weights,shapes)
    prompt=json.loads(Path("/prior/float64/run.json").read_bytes())["prompt"]
    prompts={"A":prompt,"B":prompt[:3]+prompt[3:24][::-1]+prompt[24:]}
    receipt=dict(scope="CPU kernel-source replay, no physical execution or ISA authorization",
                 model=cohort.plan["weights_sha256"],base=pin,slots=2,arenas=cohort.arenas,
                 prompts=prompts,slot_refusals=5,hardware_submissions=0,steps=[],host_panel_substitution=panel)
    refs={}
    def evaluate(name, lanes, inputs, *, prefill=False, prepared=None):
        raw,meta=prepared or cohort.emit(lanes,prefill=prefill)
        (out/(name+".tsv")).write_bytes(raw)
        (out/(name+".json")).write_text(json.dumps(meta,indent=2)+"\n")
        verify_binding(lib,raw,meta["sha256"])
        t=meta["t"]
        token_ids=np.array(inputs,"<i4").view("u1")
        rope=coefficients(t,0) if prefill else np.concatenate([coefficients(1,x.past) for x in lanes])
        for pd,io in enumerate(meta["io"]):
            if "@rope" in io:view(banks,pd,io["@rope"])[:]=rope
            if "token_ids" in io:
                ids=view(banks,pd,io["token_ids"])
                ids.fill(0)
                ids[:len(token_ids)]=token_ids
        traffic=[] if panel else None
        layers,runs,copies=run_stream(banks,raw,meta["layers"],t,lib,False,traffic)
        logits,=[view(banks,pd,io["logits"]).view("<f4").reshape(t,130560) for pd,io in
                 enumerate(meta["io"]) if "logits" in io]
        check(np.isfinite(logits).all() and np.isfinite(layers).all(),"nonfinite output")
        batch=[]
        for i,lane in enumerate(lanes):
            rows=slice(None) if prefill else slice(i,i+1)
            y=logits[rows]
            h=layers[:,rows]
            state={}
            for pd,io in enumerate(meta["io"]):
                for key,desc in io.items():
                    if key.startswith(str(i)+"/"):
                        data=view(banks,pd,desc)
                        check(np.isfinite(data.view("<f4")).all(),"incomplete cache")
                        state[key.split("/",1)[1]]=sha256(data).hexdigest()
            check(len(state)==84,"incomplete cache")
            batch.append(dict(token=int(y[-1].argmax()),logits=sha256(y.tobytes()).hexdigest(),
                              layers=sha256(h.tobytes()).hexdigest(),kv=state))
        item=dict(name=name,tokens=inputs,launches=runs,handoff_bytes=copies,owners=meta["slots"],
                  past=meta["past"],digest=meta["sha256"],rows=batch)
        if panel:
            check(len(traffic)==295,"missing panel")
            item["projection_x_w_y"]=[sum(row[i] for row in traffic) for i in (3,4,5)]
        receipt["steps"].append(item)
        print(name,meta["past"],runs,[r["token"] for r in batch],flush=True)
        return batch,logits,layers
    for ident,limit in (("A",6),("B",4)):
        inputs=prompts[ident]
        for i in range(limit):
            lane=Lane(0,0 if not i else 27+i)
            rows,logits,layers=evaluate(f"serial-{ident}{i}",[lane],inputs,prefill=i==0)
            refs[ident,i]=rows[0]
            if ident=="A":
                with np.load(f"/evidence/numerics_final/graph/call-{i:02d}.npz") as original:
                    for k,x in (("logits",logits),("layers",layers)):
                        check(x.tobytes()==original[k].tobytes(),"single lane differs from frozen graph")
            inputs=[rows[0]["token"]]
    check(refs["A",0]["kv"]!=refs["B",0]["kv"],"independence probe did not separate histories")
    # A continues while B joins. Change row order at every decode. Reuse B's slot without clearing it.
    schedule=[[("A",0,0)],[("A",0,1)],[("B",1,0)],[("B",1,1),("A",0,2)],
              [("A",0,3),("B",1,2)],[("B",1,3),("A",0,4)],[("A",0,5)],[("A",1,0)]]
    verified=0
    queue=ResidentBatch(cohort)
    keys={}
    for turn,group in enumerate(schedule):
        if turn==6:queue.release(keys["B"])
        pre=group[0][2]==0
        if pre:
            key=group[0][0]
            keys[key]=queue.open("fresh" if turn==7 else key)
        lanes=[Lane(slot,27+i if i else 0) for a,slot,i in group]
        inputs=prompts[group[0][0]] if pre else [refs[a,i-1]["token"] for a,_,i in group]
        ticket,raw,meta=queue.begin(keys[a] for a,_,_ in group)
        check(meta["slots"]==[x.slot for x in lanes] and meta["past"]==[x.past for x in lanes],"wrong owner")
        rows,_,_=evaluate(f"live-{turn}",lanes,inputs,prefill=pre,prepared=(raw,meta))
        queue.complete(ticket,confirmed=True)
        for row,(a,_,i) in zip(rows,group,strict=True):
            check(row==refs[a,i],"interleaving changed KV, layers, or logits")
            verified+=1
    receipt.update(matched=verified,reordered_pairs=3,all_cache_tensors_per_row=84,
                   lane_reuse=True,independent_mixed_outputs=True,physical_performance=None)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("PASS",verified,"reordered and reused requests",flush=True)

if __name__=="__main__":
    main(Path(sys.argv[1]), "--panel" in sys.argv[2:])
