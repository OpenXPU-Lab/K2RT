"""Independent offline replay of CLI fixtures. Device health/counters are checked externally."""
from hashlib import sha256
import json
import re
from pathlib import Path
import struct
import sys

REFERENCE = "747ec8e02e5270f02c4954b24e2c2d956e0007762734cccbe61ce698d9d38fb6"
XB, YB, EDGE = 67109376, 16896, 16384
SAMPLE = struct.Struct("<IIIIQQQQ32s32s32s")
ZERO = "0"*64


def check(ok, name):
    if not ok:
        raise ValueError(name)


def unique(pairs):
    d = dict(pairs)
    check(len(d) == len(pairs), "duplicate field")
    return d


def fields(d, **expected):
    for key, value in expected.items():
        check(type(d.get(key)) is type(value) and d[key] == value, key)


def digest(data):
    return sha256(data).hexdigest()


def read(folder):
    return json.loads((Path(folder)/"pipeline.json").read_bytes(), object_pairs_hook=unique)


def ordered(*times):
    check(all(type(t) is int and t > 0 for t in times) and list(times) == sorted(times), "event order")


def host_key(host):
    keys = ("kind","build","bdf","boot_id","driver","rust","xre","xdnn")
    check(all(type(host.get(k)) is str and "\n" not in host[k] for k in keys), "host fields")
    prefix = "pipeline/v2/k200/0->1/host/f32/4096x4096/sum1/scale:-0.5,17/gather"
    return digest(("\n".join([prefix]+[host[k] for k in keys])+"\n").encode("ascii"))


def validate_host(d):
    h = d["host"]
    check(type(h) is dict and type(h.get("available")) is bool, "host evidence")
    if not h["available"]:
        fields(d, calibrated=0, profile=ZERO)
        return
    check(h["kind"] in ("device","mock") and h["bdf"]==d["bdf"], "host kind and BDF")
    check(re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}",h["boot_id"]), "boot UUID")
    check(re.fullmatch(r"[0-9a-fA-F]{8,64}",h["driver"]), "driver identity")
    for k in ("rust","xre","xdnn"):
        check(re.fullmatch("[0-9a-f]{64}",h[k]) and h[k]!=ZERO,"hash "+k)
    check(re.fullmatch(("mock-" if h["kind"]=="mock" else "")+"[0-9a-f]{64}",h["build"]), "build key")
    fields(d, profile=host_key(h) if d["stage"] else ZERO)


def check_host(d, boot_id, driver_srcversion, rust_sha, xre_sha, xdnn_sha, build_id):
    """Require V2 and match externally pinned device identity, even for zero launch."""
    check("host" in d,"missing v2 host")
    validate_host(d)
    fields(d["host"], available=True, kind="device", bdf="0000:01:00.0", boot_id=boot_id,
           driver=driver_srcversion, rust=rust_sha, xre=xre_sha, xdnn=xdnn_sha, build=build_id)
    return d


def assess(stage, mode, folder):
    root = Path(folder)
    check(type(stage) is int and stage in (0, 2, 5, 8) and mode in ("local","pipe","auto"), "arguments")
    n = max(2, stage)
    d = read(folder)
    y = (root/"y.bin").read_bytes()
    ts = [json.loads(line, object_pairs_hook=unique)
          for line in (root/"tiles.jsonl").read_bytes().splitlines()]
    offset = 8 if mode == "auto" else 0
    check(type(d["mode"]) is int and d["mode"] in (1, 2), "chosen mode")
    pipe = d["mode"] == 2
    fields(d, stage=stage, requested=mode, tiles=n, offset=offset, bdf="0000:01:00.0",
           ordinal=0, dtype="float32", shape=[n*4096,4096], axis=1, nodes=["reduce_sum","scale"],
           scale=-0.5, bias=17.0, audit=int(not stage), route="host" if pipe else "resident")
    if mode != "auto":
        fields(d, mode=1 if mode=="local" else 2, sample_count=0, calibrated=0)
    else:
        check(d["sample_count"] in (0,4) and d["calibrated"] in (0,1), "measurement status")
        if not d["sample_count"]:
            fields(d, calibrated=0)
        if not d["calibrated"]:
            fields(d, mode=1)
    if "host" in d:  # v1 historical records use the original schema
        validate_host(d)
    check(len(y)==EDGE*stage and len(ts)==n and len(d["owners"])==2, "coverage")
    gen, start, end = d["generation"], d["go_ns"], d["gathered_ns"]
    ordered(gen, start, end)
    check(start < end, "elapsed")
    owners = d["owners"]
    check(owners[0]["pid"] != owners[1]["pid"], "child identity")
    for pd, o in enumerate(owners):
        check(all(type(v) is int and v>=0 for v in o.values()) and o["pid"]>0, "owner fields")
        k = n if pipe else (n//2 if pd==0 else n-n//2)
        sink = pipe and pd==1
        size = 4*YB if sink else k*(XB+(1 if pipe else 2)*YB)
        allocs = 2 if sink else 2*k
        fields(o,pd=pd,allocations=allocs,frees=allocs,page_bytes=131072,total_pages=64512,
               h2d_bytes=size+(k*EDGE if sink else 0),
               d2h_bytes=k*2*YB if sink else size+(k*EDGE if pipe else 0),
               guard_bytes_checked=k*(1024 if pipe else 1536),
               launches=k*(1 if pipe else 2) if stage else 0)
        check(o["initial_pages"]+(2 if sink else k*512) <= o["resident_pages"] <=40960,
              "residency")
        ordered(gen, o["filled_ns"], start, end, o["checked_ns"])
        if stage:
            ordered(start, o["first_submit_ns"], o["last_wait_ns"], end)
        else:
            fields(o, first_submit_ns=0, last_wait_ns=0)
    proof = (Path(__file__).resolve().parents[2]/"tensor/card_reduce/reference.sha256").read_bytes()
    proof = proof.replace(b"\r\n", b"\n")
    check(digest(proof)==REFERENCE, "integer oracle")
    lines = proof.decode("ascii").splitlines()
    hashes = bytearray()
    overlaps = []
    for i,t in enumerate(ts):
        row, before, mid = lines[i+offset].split()
        check(int(row)==(i+offset)*4096, "oracle offset")
        hashes.extend(bytes.fromhex(before))
        producer = 0 if pipe else int(i>=n//2)
        consumer = 1 if pipe else producer
        slot = i%2 if pipe else i-producer*(n//2)
        fields(t, tile=i, before=before, after=before, producer=producer, consumer=consumer, slot=slot,
               edge_d2h=EDGE if pipe else 0, edge_h2d=EDGE if pipe else 0)
        first = 8390656+int(row)
        sums = range(first, first+4096)
        check(digest(struct.pack("<4096f", *sums))==mid, "integer sum")
        out = struct.pack("<4096f", *((34-v)/2 for v in sums))
        if stage:
            check(y[i*EDGE:(i+1)*EDGE]==out, "final output")
            fields(t, intermediate=mid, output=digest(out))
            ordered(start, t["submit_ns"], t["reduce_wait_ns"], t["scale_submit_ns"],
                    t["scale_wait_ns"], t["read_ns"], t["delivered_ns"], end)
            ordered(owners[producer]["first_submit_ns"], t["reduce_wait_ns"], owners[producer]["last_wait_ns"])
            ordered(owners[consumer]["first_submit_ns"], t["scale_submit_ns"], t["scale_wait_ns"],
                    owners[consumer]["last_wait_ns"])
        else:
            fields(t, intermediate=digest(struct.pack("<f",-12345.)*4096),
                   output=digest(struct.pack("<f",-23456.)*4096), scale_submit_ns=0, scale_wait_ns=0)
        ordered(start, t["read_ns"], t["delivered_ns"], end)
        if pipe:
            ordered(start, t["submit_ns"], t["reduce_wait_ns"], t["downloaded_ns"],
                    t["forwarded_ns"], t["uploaded_ns"], t["scale_submit_ns"] if stage else t["read_ns"])
            if i>=2:
                ordered(ts[i-2]["delivered_ns"],t["submit_ns"])
            if i:
                prev = ts[i-1]
                ordered(prev["downloaded_ns"], t["submit_ns"])
                ordered(prev["read_ns"], t["uploaded_ns"])
                if stage:
                    overlaps.append(max(0,min(prev["read_ns"],t["downloaded_ns"])-
                                        max(prev["forwarded_ns"],t["submit_ns"])))
        else:
            fields(t, downloaded_ns=0, forwarded_ns=0, uploaded_ns=0)
            if not stage:
                fields(t, submit_ns=0, reduce_wait_ns=0)
            elif slot:
                ordered(ts[i-1]["read_ns"], t["submit_ns"])
    if stage:
        fields(d, inputs=digest(hashes), outputs=digest(y))
        if "host" in d and not d["host"]["available"]:
            check(not (root/"calibration.bin").exists(), "unusable sample")
            d["go_to_gather_ns"] = end-start
            d["host_interval_intersection_ns"] = overlaps
            return d
        check(d["profile"]!=ZERO and len(bytes.fromhex(d["profile"]))==32, "profile")
        edge = n*EDGE if pipe else 0
        sample = SAMPLE.pack(d["mode"],n,1,0,start,end,edge,edge,
                             sha256(hashes).digest(),sha256(y).digest(),bytes.fromhex(d["profile"]))
        check((root/"calibration.bin").read_bytes()==sample+digest(sample).encode(), "sample")
    else:
        fields(d,profile=ZERO,inputs=ZERO,outputs=ZERO)
        check(not (root/"calibration.bin").exists(), "unexpected sample")
    d["go_to_gather_ns"] = end-start
    d["host_interval_intersection_ns"] = overlaps
    return d


def check_auto(folder, train):
    """Recompute a CLI holdout from successful ABBA (or BAAB) runs in chronological order."""
    check(len(train)==4, "training count")
    stage = read(folder)["stage"]
    check(stage>0, "measured work")
    ds = [assess(stage,read(x)["requested"],x) for x in train]
    check([d["requested"] for d in ds] in (["local","pipe","pipe","local"],
          ["pipe","local","local","pipe"]), "orders")
    out = assess(stage,"auto",folder)
    for i,d in enumerate(ds):
        fields(d, inputs=ds[0]["inputs"], outputs=ds[0]["outputs"], profile=out["profile"])
        check(d.get("host")==out.get("host") and d["profile"]!=ZERO, "comparable host")
        check(d["gathered_ns"]<(ds[i+1] if i<3 else out)["generation"], "pre-existing samples")
    check(out["inputs"]!=ds[0]["inputs"] and out["outputs"]!=ds[0]["outputs"], "holdout")
    pairs = [{r["mode"]:r["go_to_gather_ns"] for r in ds[i:i+2]} for i in (0,2)]
    chosen = 2 if all(p[2]*100<=p[1]*95 for p in pairs) else 1
    fields(out, calibrated=1, sample_count=4, mode=chosen)
    out["pairs_local_pipe_ns"] = [[p[1],p[2]] for p in pairs]
    return out


if __name__=="__main__":
    if len(sys.argv)==6 and sys.argv[1]!="auto":
        raise SystemExit("expected STAGE MODE DIR, or auto DIR A B B A")
    if len(sys.argv)==7 and sys.argv[1]=="auto":
        result = check_auto(sys.argv[2],sys.argv[3:])
    elif len(sys.argv)==4:
        result = assess(int(sys.argv[1]),sys.argv[2],sys.argv[3])
    else:
        raise SystemExit("expected STAGE MODE DIR, or auto DIR A B B A")
    print(json.dumps(result,indent=2))
