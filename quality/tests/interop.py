# SPDX-License-Identifier: Apache-2.0
"""Optional interop with the trusted GGML model package."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_block import put,b,canon,sha


from k2rt_quality.wide import aligned
from k2rt_quality.cpu_shapes import expected


def full():
    from test_review75 import synthetic,capture
    for depth,ff in ((64,5632),(128,6144)):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            d=root/"right"
            d.mkdir()
            key=synthetic(d,d=depth,ff=ff)
            report,_=capture(d,key,take=[400])
            pins=b.document(d/"positions.json",key)
            raw=(d/"ids.i32").read_bytes()
            p=dict(tag="m",chunk=0,schema="block.compare.v1",model="f"*64,corpus=b.MINI["corpus"],
                sequence=put(root/"seq.i32",raw),add_bos=0,vocab=3,bos_id=None,
                input=put(root/"ids.i32",raw),contract=pins["contract"],tokenizer="d"*64,
                vocab_receipt="e"*64)
            common=dict(model=p["model"],input=p["input"],exit=0,loader="b"*64,environment="f"*64)
            p["right"]=dict(common,mode="STACK",identity=pins["identity"],receipt="8"*64,
                positions=key,scores=pins["scores"],binary="3"*64,conversion="5"*64,
                index=put(d/"index.json",report))
            f=root/"left"
            f.mkdir()
            a=p["left"]=dict(common,mode="CAP64",layout="repack",source=b.SOURCE,
                identity="7"*64,receipt="9"*64,binary="a"*64,
                scores=put(f/"scores.f32",(d/"scores.f32").read_bytes()))
            a["ledger"]=put(f/"ledger.jsonl",("".join(canon(e)+"\n" for e in b.ledger(p,a))).encode())
            with patch.dict(b.P.MODELS,{"m":("fixture",p["model"],p["sequence"],512,3,0)}):
                r=b.inspect(root,put(root/"plan.json",p))
                assert r["changed_rows"]==0 and r["standard"]["top1_hits"]==[255,255]
                assert r["diagnostic"]["top1_hits"]==[511,511]
                print(depth,ff,"full75 streams and NLL ok")


def wide():
    from test_wide import sample, capture
    import review_wide
    import test_wide_quality as qa
    tested=0
    for edition in ("short","long"):
        for d,ff in ((128,6144),(64,5632)):
            for width in (128,129):
                with TemporaryDirectory() as t:
                    root=Path(t)
                    r,pins,pin=sample(root,d,ff,edition,512,width)
                    report,_=capture(root,pin,take=[255,256,257,386,387,511])
                    raw=(root/"ids.i32").read_bytes()
                    with patch.object(qa.wide,"owner_review",review_wide.review),patch.dict(
                            qa.wide.MODELS,{"m":("fixture",pins["model"],None,512,3,0,2,"fixture")}):
                        right=qa.capture(root,pins)
                        left=qa.cpu(root,pins,width,512,"score" if edition=="long" else "all")
                        exact=qa.wide.paired(left,right,[root/"cpu.f32",root/"scores.f32"])
                        assert exact["first_score_word"] is None
                        assert exact["standard"]["targets"]==255
                        assert right[1]["standard"]["nll_sum"]==report["standard"]["nll_sum"]
                    p=dict(model="8"*64,input=pins["input"],vocab=3,source=pins["model"],
                        identity=pins["identity"],contract=pins["contract"],layers=2,edition=edition)
                    for letter in ("U","W"):
                        mode=letter+str(width)
                        ledger=expected(p,mode,"repack")
                        result=aligned(p,mode,"repack",ledger,report,raw)
                        assert sum(q["scored"] for q in result["waves"])==255
                        assert result["common_slices"]==(8 if width==128 else 14)
                        tested+=1
                        for i,k,value in ((257,"query_rows",0),(511,"head_rows",129),
                                          (255,"padded_keys",0),(387,"final_norm","head"),
                                          (510,"target_index",None),(511,"target_index",512)):
                            q=report["index"][i]
                            old=q[k]
                            q[k]=value
                            try:aligned(p,mode,"repack",ledger,report,raw)
                            except ValueError:pass
                            else:raise AssertionError(k)
                            q[k]=old
    print(tested,"synthetic alignments,",6*tested,"rejections")


def generation():
    from test_trajectories import job,base
    from model_generation import check_receipt,inspect
    from test_trajectory import folders,review
    request=job("stack-generate",prefix=65,end=[2],limit=7)
    for diff in (False,True):
        with TemporaryDirectory() as tmp:
            paths,keys=folders(Path(tmp),base(request,66,3),diverge=diff)
            for arm in paths:
                assert inspect(paths[arm],keys[arm],binary=True)["stop"]=="eog"
            packet=review(paths,keys,check=check_receipt)
            assert packet["summary"]["shared"]==2-int(diff)
            assert packet==review(paths,keys,check=check_receipt,evidence=packet)
    print("generation: closed matching and diverged trajectories")


def teacher_shapes():
    from model_teacher import events,totals,widths
    from k2rt_quality import adapter,kv,compact
    count = 0
    for cap in (256,512):
        for prefix in (1,17,64,65,129,cap-6):
            for dirty in (0,1):
                for mode in range(4):
                    n=22
                    m=min(64,prefix)
                    cold=cap*(n*1024+4+8*m)+(2*n+1)*8192
                    plan=dict(prefix=prefix,selection=mode,dirty=dirty,
                              source=dict(layers=n,m=m,vocab=3,private=cold))
                    if cap==512:
                        plan["capacity"]=cap
                    cfg=dict(plan=sha(canon(plan).encode()),model="1"*64,input="2"*64,
                             program="3"*64,layers=n,vocab=3,**plan)
                    t=totals(plan)
                    ops=t["flash"]
                    report=dict(t,v=73,closed=True,plan=plan,model=cfg["model"],input=cfg["input"],
                                binding=[1,2,int("1"*16,16),*range(1,155)],hidden_bytes=t["emitted"]*8192,
                                events=list(events(plan,audit=True)),roots=[4,4,7,0,0,0],
                                kv=[cold,ops,ops,1024*n*t["rows"],ops,t["batches"],t["rows"],6*t["truncations"]])
                    if mode==3:
                        report["widths"]=widths(plan)
                    data=[{"value":"4"*64}]*t["emitted"]
                    records=adapter.convert(cfg,report,*(compact.Inventory(data,"value") for _ in range(2)))
                    assert len(kv.inspect(cfg,records))==t["emitted"]
                    count+=1
    print(count,"teacher width and position alignments")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        sys.exit("python -IB quality/tests/interop.py TRUSTED_MODEL_DIR")
    model = Path(sys.argv[1]).resolve(strict=True)
    for name in ("review75.py", "review_wide.py", "tests/test_review75.py", "tests/test_wide.py"):
        if not (model/name).is_file():
            sys.exit("missing model fixture or reader " + name)
    sys.path[:0] = [str(model/"tests"), str(model)]
    full()
    wide()
    if (model/"model_generation.py").is_file():
        generation()
    if (model/"model_teacher.py").is_file():
        import model_teacher
        if hasattr(model_teacher,"widths"):
            teacher_shapes()
