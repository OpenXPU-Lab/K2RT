"""Offline cross-check of private hot graph data, independent of device window health."""
import argparse,json,struct,sys
import os
from pathlib import Path
from fixture import EVIDENCE,BUILD,SRC,check,sha,validate
from gfx_review import PINS_FULL
from graph_sum import validate_sum
from verify_gfx import verify,unique
sys.path.insert(0,str(SRC/"runtime/moe"))
from iq_native import pack
from reference import grids,project

CONTROL=["c5aa00ebb16c27ed5bff66b477229c7751a1f95d461d5639e1588f89ec388b1c",
         "57a45eede2ecde07a0bd5e8cc2fa59862ff514a21f508f17e0b37c858219aaa9",
         "bf5f82c8dc4deea53023b8141cef15cb9fd6947e52d8793919fabf8fdbe1a83e",
         "0d0f3e9eaebd1d11e48cbd42f69274d4df8863eddfd3fd90146303ff993b43a4"]

def run(base,mode,out):
    def read(name): return (base/name).read_bytes()
    def record(name): return json.loads(read(name),object_pairs_hook=unique)
    def digest(name): return sha(read(name))
    d=record("summary.json")
    h=record("hook.json")
    check(d["arm"]==mode and d["same_control_logits"] is True and d["capture"] is True,"mode")
    check(d["audit"]==dict(prefill_calls=234,k2rt_single_row_calls=0),"prefill trace")
    check(d["hook"]["device_submissions"]==int(mode=="GFL2"),"submissions")
    check(h["call"]==4 and h["pid"]>0 and h["threads"]>0 and h["tokens"]==1 and
          h["ids"]==[124,94,223,248,86,83,157,131] and h["type"]==16 and h["k"]==512 and h["n"]==2048 and
          h["q_bytes"]==[292,584,4672] and h["weight_stride"]==[132,270336] and
          h["dst_stride"][:2]==[4,8192] and h["src_stride"][:2]==[4,2048] and
          all(d["hook"][k]==v for k,v in h.items()),"hook")
    binaries={f:digest(f) for f in ("greedy-common-lean","libggml-cpu.so.0","libllama.so.0","../iq-includes/libk2rt_iq_grouped.so")}
    check(list(binaries.values())==[d[k+"_sha256"] for k in ("runner","cpu","libllama","iq")],"binary")
    check(d["runner_sha256"]=="314580215180e2eb8f1b9ae4653d2311b0fe60c9e24556ac8e8d8df75ee92ada" and
          d["libllama_sha256"]=="aca0fab515b9e431f9d0c7dd9228b268a8c17ae060b2396bf13f188aeb89d50b" and
          d["iq_sha256"]=="82df98f185d05ede6135bb2b5d7173ac4ce88410800d8f69052fb266f9f86154","ABI")
    if mode=="GFX":
        check(d["cpu_sha256"]=="1e6a5bc85453421a35392c5b2f170d588181c6458c3230ebf51b547c48471ad5","GFX CPU")
    files=["request.bin","arena.bin","result.bin"]
    req,w,y=map(read,files)
    x=read("activation.f32")
    check(len(x)==16384 and sha(x)==d["hook"]["activation"],"activations")
    nt,perm=validate(req,w,len(y))
    check(nt==64 and perm==[3,2,6,7,1,0,5,4],"physical order")
    tab=grids(Path(os.environ["K2RT_GGML_HEADER"]).resolve(strict=True))
    for i,v in enumerate(perm):
        row=struct.unpack_from("<512f",x,2048*i)
        check(pack(row)==req[2112+i*640:2696+i*640],"native Q8_K")
        oracle=project(w[270336*v:270336*(v+1)],row,2048,"IQ2_XXS",tab)
        check(struct.pack("<2048f",*oracle)==y[i*8192:(i+1)*8192],"down reference")
    check(list(map(digest,files))==PINS_FULL and d["hook"]["matches_frozen"] is (mode=="GFL2") and
          d["hook"]["sha256"]==dict(zip(files,PINS_FULL)),"frozen identity")
    rows=[read(f"row.hot0.{i}.f32") for i in range(4)]
    check(all(len(r)==993280 for r in rows) and list(map(sha,rows))==d["hot_sha256"]==CONTROL,"logits")
    check([a["ids"] for a in d["runs"]]==[[727,1146,2784,11]]*2,"tokens")
    result=dict(mode=mode,graph=str(base),binaries=binaries,hook=h,raw_sha=sha(x),
                activation_matches_earlier=sha(x)=="0b285f297d05765dea9b809aa50fc6c82e3f7f673ee96dd0a317cceb1f78a4cf",
                input_pins=PINS_FULL,native_q8_bytes=4672,down_words=16384,logit_words=993280,logit_sha=CONTROL)
    if mode=="GFL2":
        proc=record("child.json")
        check(proc["parent"]==h["pid"] and proc["parent"]!=proc["child"] and proc["child"]>0 and
              proc["status"]==0 and 0<proc["start_ns"]<proc["end_ns"] and proc==d["hook"]["child"],"child")
        check(verify(base,"run","iq2full")==d["hook"]["checked"],"events")
        check(read("published.bin")==read("y.bin")==y,"downstream publication")
        check(all(digest(name)==pin for name,pin in d["hook"]["child_sha256"].items()),"child release")
        check(validate_sum(base)==d["downstream"],"actual downstream")
        result.update(published_words=16384,child=proc,downstream=d["downstream"])
    else:
        check(not any((base/n).exists() for n in ("child.json","y.bin","published.bin","xre.csv")),"capture")
    out.mkdir(exist_ok=False)
    (out/"graph.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("mode",choices=("GFX","GFL2"))
    p.add_argument("label")
    args=p.parse_args()
    check(args.label.isalnum(),"label")
    run(args.base,args.mode,EVIDENCE/args.label)
