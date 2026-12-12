#!/usr/bin/env python3
"""Replay one fresh activation upload, graph execution, wait and output per sample."""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys

if __package__:
    from .replay_resident10 import MODE_BITS, integers, queue_delta, require
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from replay_resident10 import MODE_BITS, integers, queue_delta, require


DATA = Path(__file__).resolve().parents[1] / "docs/research/requests10.json"
DATA_SHA256 = "ae2b4dca13567f96267898a707ea411b438e146ef8928df5a931a6721db24286"
WORKLOADS = ("wide", "q4", "tail", "batch", "branch", "tiny", "wide32")
WINDOWS = {"real": WORKLOADS, "compact": WORKLOADS[:-1],
           "final": ("wide", "q4", "batch", "branch", "tiny", "tail", "wide32"),
           "raw": ("wide", "q4", "batch", "branch", "tiny", "tail", "wide32")}
AUTOMATIC = ("final", "raw")
PHASE_FIELDS = ("upload_ns", "launch_ns", "wait_ns", "download_ns")
COUNT_FIELDS = ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
                "launch_attempts", "launches", "waits", "allocations", "releases", "bindings")
SAMPLES = 12


def requests_for(phase):
    positions = (("auto", False),) if phase in AUTOMATIC else (
        ("single", False), ("stripe", False), ("stripe", True), ("single", True))
    return [(workload, strategy, reverse) for workload in WINDOWS[phase] for strategy,reverse in positions]


def layout_for(phase, workload):
    return "padded" if phase == "real" or workload == "wide32" else "compact"


def expected_counters(spec, layout, plans):
    m, k, mode = (spec[key] for key in ("m", "k", "mode"))
    a_bits = MODE_BITS[mode][0]
    groups = k // 32
    max_rows = 64 // groups
    rows = [min(max_rows,m-start) for start in range(0,m,max_rows)]
    x_bytes = sum((32 + (groups-1)*(32 if layout=="padded" else (tile+3)//4*4)) * (32*a_bits//8)
                  for tile in rows)
    shapes = [shape for domain in plans.values() for shape in domain]
    y_bytes = sum(row*width*4 for row,width,_,_,_ in shapes)
    return SAMPLES*x_bytes*len(plans), SAMPLES*y_bytes, len(shapes)*SAMPLES


def replay(document):
    require(document["schema"]==1 and document["scope"]=="warm-request-update-execute-terminal-wait-readback" and
            document["samples_per_block"]==SAMPLES and document["counter_fields"]==list(COUNT_FIELDS) and
            document["phase_fields"]==list(PHASE_FIELDS), "timing scope and counter schema")
    windows = [window["kind"] for window in document["windows"]]
    require(list(document["workloads"])==list(WORKLOADS) and windows in (list(WINDOWS)[:-1],list(WINDOWS)),
            "workload or window inventory")
    outputs = {}
    for window in document["windows"]:
        phase = window["kind"]
        require([(c["workload"],c["strategy"],c["reverse"]) for c in window["cases"]]==requests_for(phase),
                "case and strategy order")
        data = defaultdict(lambda: defaultdict(list))
        metadata = {}
        for case in window["cases"]:
            name, strategy, reverse, layout = (case[k] for k in ("workload","strategy","reverse","layout"))
            spec = document["workloads"][name]
            refs = spec["references"]
            mode, scale, m, k, widths = (spec[key] for key in ("mode","scale","m","k","widths"))
            require(integers([m,k,*widths],least=1) and widths and k%32==0 and k<=2048 and
                    mode in MODE_BITS and scale in ("f16","f32") and len(refs)==2 and refs[0]!=refs[1] and
                    all(len(x)==len(widths) and integers(x) for x in refs) and case["outputs"]==refs,
                    "logical shape or readback references")
            require(layout==layout_for(phase,name) and (layout=="padded" or scale=="f16") and
                    type(reverse) is bool, "observed activation layout or ordering flag")
            require(case["entry"]==(["select",3] if phase in AUTOMATIC else ["bound-image",1]) and
                    case["pack_inputs"] is (phase=="raw"), "entry, offered images or timed input packing")
            plans = case["plans"]
            dual = strategy=="stripe" or (phase in AUTOMATIC and name in ("wide","q4","branch","wide32"))
            require(list(plans)==(["0","1"] if dual else ["0"]) and all(plans.values()), "observed active PD route")
            shapes = [shape for domain in plans.values() for shape in domain]
            require(all(len(shape)==5 and integers(shape,least=1) and shape[0]<=m and shape[1]%128==0 and
                        shape[2]*32==k and shape[3]==mode and shape[4]==1 for shape in shapes) and
                    sum(a*b for a,b,_,_,_ in shapes)==m*sum((w+127)//128*128 for w in widths), "physical geometry")
            h2d, d2h, launches = expected_counters(spec,layout,plans)
            queued = case["queues"]
            require(len(queued)==2 and all(len(lanes)==8 and integers(lanes) for lanes in queued) and
                    [sum(lanes) for lanes in queued]==[4*SAMPLES*len(plans.get(str(pd),[])) for pd in (0,1)],
                    "raw physical launch delta")
            strategy_key = (name,strategy)
            signature = (layout,plans,h2d,d2h,launches)
            require(metadata.setdefault(strategy_key,signature)==signature, "physical shape or traffic differs across orders")
            require([block["cycle"] for block in case["blocks"]]==[reverse,not reverse,not reverse,reverse],
                    "four-block call order")
            for block in case["blocks"]:
                cycle, samples, counters, timings = (block[key] for key in ("cycle","samples_ns","counters","phases_ns"))
                require(type(cycle) is bool and len(samples)==SAMPLES and integers(samples,least=1) and
                        len(timings)==4 and integers(timings,least=1) and sum(timings)<=sum(samples),
                        "sample or phase accounting")
                require(counters==[h2d,d2h,0,0,0,launches,launches,SAMPLES*len(plans),0,0,0],
                        "activation upload, result download, physical launches or terminal waits")
                data[strategy_key]["cycle" if cycle else "split_calls"].extend(samples[1:])
        rows = defaultdict(dict)
        for (name,strategy), modes in data.items():
            layout,plans,h2d,d2h,launches = metadata[name,strategy]
            count = 22 if phase in AUTOMATIC else 44
            require(set(modes)=={"cycle","split_calls"} and all(len(values)==count for values in modes.values()), "warm samples")
            rows[name][strategy] = dict(request_us={key:median(v)/1000 for key,v in modes.items()},
                                        warm_samples_per_method=count, layout=layout, pack_inputs=phase=="raw",
                                        active_pds=list(map(int,plans)),
                                        h2d_B=h2d//SAMPLES,d2h_B=d2h//SAMPLES,
                                        launches=launches//SAMPLES,waits=len(plans))
        outputs[phase] = dict(rows)
    return outputs


def option(argv, key, default=None):
    key = "--"+key
    return argv[argv.index(key)+1] if key in argv else default


def export_windows(work, include_raw=False):
    windows, original_plans, logical = [], {}, {}
    identity = None
    for phase in WINDOWS if include_raw else list(WINDOWS)[:-1]:
        tag = "uni10ioraw2" if phase=="raw" else "uni10io"+phase
        folder = work/"evidence"/tag
        manifest = json.loads((folder/"manifest.json").read_bytes())
        receipt = json.loads((folder/"receipt.json").read_bytes())
        pins, files = manifest["sha256"], receipt["files"]
        require(receipt["passed"] is True and all(files[key]==value for key,value in pins.items()), "stage manifest")
        current = [receipt["first"][key] for key in ("hostname","boot_id","pci","sdk","driver_srcversion","device_files")]
        require(identity is None or identity==current,"measured installation identity changed")
        identity = current

        def load(name):
            value = (work/"inputs"/pins[name]).read_bytes()
            require(sha256(value).hexdigest()==pins[name], "pinned bytes")
            return value

        runner = load("src/examples/packed/requests.py").decode("utf-8")
        provider = load("src/backends/kl1/v04/provider_cycle.inc").decode("utf-8")
        require(all(text in runner for text in ("i = 1 - rep % 2", "y = s.request(", "s.update(", "s.run()",
                    "y = s.outputs()", "samples.append(clock() - begin)", "if [sha256(data).hexdigest() for data in y] != refs[i]",
                    "s.verify_storage()", "(args.reverse, not args.reverse, not args.reverse, args.reverse)")) and
                provider.index("k2rt_v04_upload(s")<provider.index("k2rt_v04_graph_execute(s")<provider.index("k2rt_v04_download(s"),
                "pinned fresh-input cycle, wait and full readback contract")
        if phase in AUTOMATIC:
            require("PackedSession.from_codes" in runner and "images[variants[sha256(image).hexdigest()]]" in runner and
                    "if session.a.layout != args.layout" in runner, "default image and layout selection contract")
        if phase=="raw":
            loop = runner.split("i = 1 - rep % 2",1)[1].split("samples.append",1)[0]
            require(re.search(r"\bx = s\.pack\([a-zA-Z_]\w*\[i\]\) if args\.pack_inputs else a\[i\]",loop) and
                    loop.index("begin = clock()")<loop.index(".pack(")<loop.index("y = s.request(x)") and
                    "s.update(x)" in loop,
                    "raw activation packing must be inside the measured interval")
        cases = []
        for req, raw in zip(manifest["requests"],receipt["cases"],strict=True):
            argv = req["argv"]
            name = Path(option(argv,"bundle")).parent.name
            require(name in WINDOWS[phase] and raw["request"]==req and raw["passed"] is True and raw["rc"]==0 and
                    req["success"] in raw["stdout"] and raw["stdout_sha256"]==sha256(raw["stdout"].encode()).hexdigest(),
                    "controller process or case identity")
            stage_path = f"bundles/{name}/"
            require(option(argv,"bundle")=="@ROOT@/"+stage_path+"plan.json" and option(argv,"samples")=="12", "bundle or samples")
            require(raw["args"]==[a.replace("@ROOT@",manifest["root"]).replace("@NATIVE@",files["lib/libk2rt-v04-native.so"])
                                  for a in argv], "physical invocation")
            pin = pins[stage_path+"plan.json"]
            require(original_plans.setdefault(name,pin)==pin, "comparison plan changed")
            plan = json.loads(load(stage_path+"plan.json"))
            require(len(plan["inputs"])==2 and len(plan["references"])==2, "two inputs and reference sets")
            payloads = plan["inputs"]+[weight["file"] for weight in plan["weights"]]
            blobs = {item:load(stage_path+item) for item in payloads}
            require(all(sha256(blob).hexdigest()==plan["sha256"][item] for item,blob in blobs.items()), "bundle inputs or weights")
            a,b = (blobs[key] for key in plan["inputs"])
            require(a!=b and len(a)==len(b)==plan["m"]*plan["k"], "input freshness or extent")
            refs = plan["references"]
            expected = {f"input{i}/result{j}/y.bin":digest for i,row in enumerate(refs) for j,digest in enumerate(row)}
            require(raw["readback"]==req["gold"]==expected, "controller does not match full reference readbacks")
            labels = {h:i for i,h in enumerate(dict.fromkeys(h for line in refs for h in line))}
            pub_refs = [[labels[h] for h in line] for line in refs]
            modes = {w["mode"] for w in plan["weights"]}
            require(len(modes)==1, "unexpected operand format variety")
            spec = dict(m=plan["m"],k=plan["k"],widths=[w["n"] for w in plan["weights"]],
                        mode=modes.pop(),scale=plan["scale_dtype"],references=pub_refs)
            require(logical.setdefault(name,spec)==spec,"logical input or reference drift")
            images = [option(argv,"image"),*(argv[i+1] for i,x in enumerate(argv) if x=="--extra-image")]
            selected = "--select" in argv
            require(selected==(phase in AUTOMATIC) and len(images)==(3 if selected else 1) and
                    len(set(images))==len(images) and all(x.startswith("@ROOT@/") and x[7:] in pins for x in images),
                    "selector flags or offered image inventory")
            if selected:
                require(set(images)=={"@ROOT@/compact.bin","@ROOT@/f16.bin","@ROOT@/f32.bin"},"default image portfolio")
            z = json.loads(raw["logs"]["metrics.json"])
            packed = "--pack-inputs" in argv
            require(packed==(phase=="raw") and z.get("pack_inputs",False) is packed, "measured activation packing flag")
            blocks = [dict(cycle=row["cycle"],samples_ns=row["samples_ns"],
                           counters=[row["counters"][key] for key in COUNT_FIELDS],
                           phases_ns=[row["counters"][key] for key in PHASE_FIELDS]) for row in z["rows"]]
            cases.append(dict(workload=name,strategy=option(argv,"strategy","auto"),reverse="--reverse" in argv,
                              layout=option(argv,"layout","padded"),entry=["select" if selected else "bound-image",len(images)],
                              pack_inputs=packed,
                              plans=z["plans"],queues=queue_delta(raw),outputs=pub_refs,blocks=blocks))
        windows.append(dict(kind=phase,cases=cases))
    return dict(schema=1,scope="warm-request-update-execute-terminal-wait-readback",samples_per_block=SAMPLES,
                counter_fields=list(COUNT_FIELDS),phase_fields=list(PHASE_FIELDS),workloads=logical,windows=windows)


def self_test(document):
    original = replay(document)
    cold = deepcopy(document)
    cold["windows"][0]["cases"][0]["blocks"][0]["samples_ns"][0] *= 100
    require(replay(cold)==original,"first observation must stay out of the steady median")
    for path,new in ((["blocks",0,"counters",0],0),(["blocks",0,"counters",7],11),(["blocks",0,"cycle"],True),
                     (["queues",0,0],999),(["outputs",0,0],999),(["blocks",0,"phases_ns",0],10**20),
                     (["plans","0",0,2],63),(["entry",1],3),(["pack_inputs"],True)):
        bad = deepcopy(document)
        parent = bad["windows"][0]["cases"][0]
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = new
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f"negative control did not reject {path}")


def table(data):
    def microseconds(value):
        return Decimal(str(value)).quantize(Decimal("0.001"),rounding=ROUND_HALF_UP)

    print("| Window | Workload | Strategy | Layout | Pack codes | PDs | Split calls us | Cycle us | H2D B | D2H B | Launches | Waits | Warm per method |")
    print("| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for phase,workloads in data.items():
        for name,strategies in workloads.items():
            for strategy,row in strategies.items():
                split,cycle = (row["request_us"][k] for k in ("split_calls","cycle"))
                pds = ",".join(map(str,row["active_pds"]))
                packing = "yes" if row["pack_inputs"] else "no"
                counts = " | ".join(str(row[k]) for k in ("h2d_B","d2h_B","launches","waits","warm_samples_per_method"))
                print(f"| {phase} | {name} | {strategy} | {row['layout']} | {packing} | {pds} | {microseconds(split)} | {microseconds(cycle)} | {counts} |")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--from-workspace",type=Path)
    parser.add_argument("--include-raw",action="store_true",help="include verified raw-code timing when exporting private receipts")
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--table",action="store_true")
    args = parser.parse_args()
    if args.include_raw and not args.from_workspace:
        parser.error("--include-raw applies to a private workspace export")
    if args.from_workspace:
        document = export_windows(args.from_workspace,args.include_raw)
    else:
        payload = args.data.read_bytes()
        if args.data.resolve()==DATA:
            require(sha256(payload).hexdigest()==DATA_SHA256,"public evidence SHA-256 mismatch")
        document = json.loads(payload)
    result = replay(document)
    if args.self_test:
        self_test(document)
    if args.table:
        table(result)
    else:
        print(json.dumps(document if args.from_workspace else result,indent=2))


if __name__ == "__main__":
    main()
