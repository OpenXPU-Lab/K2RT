"""One loopback completion request per ordered pretokenized batch, retaining raw SSE."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, ProxyHandler, build_opener

EN=[0,608,9467,357]
ZH=[0,4863,1066,2003,15008,13630,8063,8360,1055,5478,1262,16277,6606,396]


def collect(lines, prompts, count):
    rows=[dict(ids=[],prompt=[],chunks=[],finish=None) for _ in prompts]
    usage=None
    finished=False
    for now,line in lines:
        body=line.strip()
        if not body or body.startswith(b":"):
            continue
        if finished or not body.startswith(b"data:"):
            raise ValueError("unexpected SSE record")
        value=body[5:].strip()
        if value==b"[DONE]":
            finished=True
            continue
        obj=json.loads(value)
        if obj.get("error"):
            raise ValueError(str(obj["error"]))
        if obj.get("usage"):
            usage=obj["usage"]
        for c in obj["choices"]:
            i=c["index"]
            if type(i) is not int or i<0 or i>=len(rows):
                raise ValueError("unexpected choice index")
            r=rows[i]
            if r["finish"] is not None:
                raise ValueError("chunk following completed choice")
            p=c.get("prompt_token_ids")
            if p is not None:
                if p!=prompts[i] or (r["prompt"] and p!=r["prompt"]):
                    raise ValueError(f"server changed prompt at index {i}")
                r["prompt"]=p
            tok=c.get("token_ids") or []
            if any(type(x) is not int or x<0 for x in tok):
                raise ValueError("invalid token")
            if tok:
                r["chunks"].append([now,len(tok)])
                r["ids"].extend(tok)
            if c.get("finish_reason"):
                r["finish"]=c["finish_reason"]
    if not finished or usage is None or any(r["finish"]!="length" or len(r["ids"])!=count or
                                           r["prompt"]!=p for r,p in zip(rows,prompts)):
        raise ValueError("incomplete indexed streams or missing actual prompt IDs")
    if usage["completion_tokens"]!=count*len(rows) or usage["prompt_tokens"]!=sum(map(len,prompts)):
        raise ValueError("aggregate token counts")
    return rows,usage


def dump(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def run(port,output):
    output.mkdir(parents=True,exist_ok=False)
    opener=build_opener(ProxyHandler({}))
    base=f"http://127.0.0.1:{port}"
    def metrics(target):
        try:
            with opener.open(base+"/metrics",timeout=4) as resp: data=resp.read(4<<20)
            target.write_bytes(data)
        except OSError as e:
            target.with_suffix(".error").write_text(str(e))
    batches=[("warm",[EN],8)]
    for j in range(2):
        batches += [(f"single-en-{j}",[EN],32),(f"single-zh-{j}",[ZH],32),
                    (f"same-{j}",[EN]*8,32),(f"mixed-{j}",[EN,ZH]*4,32),
                    (f"reverse-{j}",[ZH,EN]*4,32)]
    for name,prompts,count in batches:
        request=dict(model="minicpm",prompt=prompts,temperature=0,max_tokens=count,ignore_eos=True,
                     stream=True,return_token_ids=True,stream_options={"include_usage":True})
        dump(output/f"{name}.request.json",request)
        metrics(output/f"{name}.before.prom")
        req=Request(base+"/v1/completions",data=json.dumps(request).encode(),
                    headers={"Content-Type":"application/json"})
        start=time.monotonic_ns()
        with (output/f"{name}.sse").open("xb") as raw,opener.open(req,timeout=120) as resp:
            def lines():
                for line in resp:
                    now=time.monotonic_ns()
                    raw.write(line)
                    yield now,line
            rows,usage=collect(lines(),prompts,count)
        end=time.monotonic_ns()
        metrics(output/f"{name}.after.prom")
        dump(output/f"{name}.json",dict(name=name,start_ns=start,end_ns=end,usage=usage,choices=rows))
        print(name,usage,(end-start)*1e-6,"ms",flush=True)


def selftest():
    def raw(o):return b"data: "+json.dumps(o).encode()+b"\n"
    events=[(i,raw({"choices":[dict(index=j,prompt_token_ids=p,token_ids=[j+6],finish_reason="length")]}))
            for i,(j,p) in enumerate([(1,ZH),(0,EN)])]
    usage={"completion_tokens":2,"prompt_tokens":len(EN)+len(ZH)}
    events.extend([(3,raw({"choices":[],"usage":usage})),(4,b"data: [DONE]\n")])
    ok,_=collect(events,[EN,ZH],1)
    assert [r["ids"] for r in ok]==[[6],[7]]
    for bad in (events[:-1],events[1:],events[:1]+events,[(0,raw({"choices":[{"index":-1}]}))]+events):
        try: collect(bad,[EN,ZH],1)
        except ValueError: continue
        raise AssertionError("did not reject malformed SSE")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=18481)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    selftest()
    if a.out is not None:
        if not 1024<=a.port<=65535:p.error("invalid private port")
        run(a.port,a.out)
