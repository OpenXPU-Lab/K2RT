"""Artificial trace to test only the offline verifier, without an SDK."""
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from audit_capture import routes
from audit_locked import compare


def case(root,extra=False):
    (root/"events").mkdir(parents=True)
    (root/"locked").mkdir()
    rows=[]
    def emit(phase,op,a,b,m,n,k):
        j=len(rows)+1
        sha=hashlib.sha256(str(j).encode()).hexdigest()
        rows.append([j,phase,op,a,b,m,n,k,0,0,sha,sha,0])
    shapes=[(2560,2048),(2048,2048),(12288,2048),(2048,6144)]
    base=1+int(extra)
    if extra:emit(0,"W",1,0,0,130560,2048)
    for i,(n,k) in enumerate(shapes*42+[(130560,2048)],base):
        emit(0,"W",i,0,0,n,k)
    for p,(name,requests,prompt) in enumerate([("single",1,4),("eight-rows",1,8),("same",8,32),
                                             ("mixed",8,72),("reverse",8,72),("single-zh",1,14)],1):
        for step in range(4):
            m=requests if step else prompt
            for layer in range(42):
                for j,(n,k) in enumerate(shapes[:2] if step else shapes):
                    emit(p,"F",4*layer+j+base,0,m,n,k)
                if step:emit(p,"G",4*layer+base+2,4*layer+base+3,m,6144,2048)
            emit(p,"F",168+base,0,requests,130560,2048)
        body=dict(phase=p,choices=[dict(index=i,prompt=[1],ids=[1,2,3,4],finish="length") for i in range(requests)])
        (root/f"locked/{name}.json").write_text(json.dumps(body))
    f=root/"events/events.tsv"
    def write():
        with f.open("w",newline="") as fp:
            w=csv.writer(fp,delimiter="\t")
            w.writerow("seq phase op id second m n k rc keep x_sha256 y_sha256 saved_bytes".split())
            w.writerows(rows)
    write()
    doc=routes(f)
    (root/"locked/routes.json").write_text(json.dumps(doc))
    return rows,write


def run():
    with tempfile.TemporaryDirectory() as d:
        a,b=Path(d)/"a",Path(d)/"b"
        case(a)
        rows,write=case(b)
        assert compare(a,b)["identical"]
        rows[169][11]="0"*64
        write()
        f=b/"events/events.tsv"
        (b/"locked/routes.json").write_text(json.dumps(routes(f)))
        q=compare(a,b)
        assert not q["identical"] and q["groups"][1]["same_input_output_diff"]==1
        for col,value in [(3,2),(5,2),(8,-6)]:
            old=rows[169][col]
            rows[169][col]=value
            write()
            try: routes(f)
            except ValueError:pass
            else:raise AssertionError("bad layer accepted")
            rows[169][col]=old
        rows.pop()
        write()
        try: routes(f)
        except ValueError:pass
        else:raise AssertionError("missing head accepted")
        a,b=Path(d)/"c",Path(d)/"d"
        case(a,True)
        rows,write=case(b,True)
        f=b/"events/events.tsv"
        rows[0][10]="c"*64
        write()
        (b/"locked/routes.json").write_text(json.dumps(routes(f)))
        assert compare(a,b)["identical"]
        rows[169][10]="d"*64
        write()
        (b/"locked/routes.json").write_text(json.dumps(routes(f)))
        try:compare(a,b)
        except ValueError:pass
        else:raise AssertionError("wrong effective head accepted")
        rows[338][3]=1
        write()
        try:routes(f)
        except ValueError:pass
        else:raise AssertionError("unused head execution accepted")
        print("synthetic trace validation succeeded")


if __name__=="__main__":
    run()
