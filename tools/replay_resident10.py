#!/usr/bin/env python3
"""Recalculate guarded resident graph timing from compact released observations."""
from argparse import ArgumentParser
from base64 import b64decode
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


DATA = Path(__file__).resolve().parents[1] / "docs/research/resident10.json"
DATA_SHA256 = "42d360a06151666cee36d431d87e297238793199dd2e2fcacfec48741b929232"
MODE_BITS = {16: (8, 8), 18: (8, 4), 19: (4, 4)}
ZERO_FIELDS = ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
               "allocations", "releases", "bindings")
MIDDLE = ("single", "auto", "shadow", "hbm")
SCHEDULES = {
    "branch": ("panel", "separate", *MIDDLE),
    "tiny": ("panel", "separate", *MIDDLE, "stripe"),
    "batch": ("panel", *MIDDLE),
    "tail": ("panel", *MIDDLE),
    "wide": ("panel", *MIDDLE),
    "q4": ("panel", *MIDDLE),
    "wide32": MIDDLE,
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integers(values, *, least=0):
    return all(type(v) is int and v >= least for v in values)


def replay(document):
    require(document["schema"] == 1 and document["scope"] == "resident-graph-terminal-wait" and
            document["repeats"] == 8 and document["samples_per_input"] == 6 and
            document["zero_fields"] == list(ZERO_FIELDS), "timing scope or counter schema")
    require([window["kind"] for window in document["windows"]] == list(SCHEDULES), "seven-window inventory")
    outputs = {}
    for window in document["windows"]:
        kind = window["kind"]
        m, k, widths = (window[n] for n in ("m", "k", "widths"))
        mode, scale = window["mode"], window["scale"]
        refs = window["references"]
        require(mode in MODE_BITS and scale in ("f16", "f32") and len(refs) == 2 and refs[0] != refs[1] and
                widths and integers([m,k,*widths],least=1) and k % 32 == 0 and
                all(len(row)==len(widths) and integers(row) for row in refs), "logical shape or independent input references")
        schedule = SCHEDULES[kind]
        require([case["route"] for case in window["cases"]] == list(schedule + schedule[::-1]),
                "forward/reverse run order or missing control")
        groups = defaultdict(list)
        expected_columns = sum((width+127)//128*128 for width in widths)
        for case in window["cases"]:
            route, plans, counts, blocks = (case[n] for n in ("route","plans","queues","blocks"))
            active = (0,1) if route == "stripe" or (route in ("auto","shadow","hbm") and kind != "tiny") else (0,)
            require(tuple(sorted(map(int,plans))) == active and all(plans[str(pd)] for pd in active), "active PD route")
            require(case["placement"] == [[int(route=="hbm"),int(route=="shadow")] for _ in active], "placement controls")
            shapes = [shape for pd in active for shape in plans[str(pd)]]
            require(all(len(shape)==5 and integers(shape,least=1) and shape[0]<=m and shape[1]%128==0 and
                        shape[2]*32==k and shape[3]==mode and shape[4]==1 for shape in shapes), "physical launch shape")
            require(sum(a*b for a,b,_,_,_ in shapes) == m*expected_columns, "logical/physical padded coverage")
            require(len(counts)==2 and all(len(lanes)==8 and integers(lanes) for lanes in counts) and
                    [sum(lanes) for lanes in counts]==[96*len(plans.get(str(pd),[])) for pd in (0,1)],
                    "physical queue issue delta")
            require(len(blocks)==2, "two activation blocks")
            steady = []
            for index, block in enumerate(blocks):
                samples = block["samples_ns"]
                require(len(samples)==6 and integers(samples,least=1), "six positive samples per activation")
                require(block["launches"]==block["attempts"]==48*len(shapes) and block["waits"]==6*len(active),
                        "repeat and terminal wait accounting")
                require(block["untimed_only"]==[0]*len(ZERO_FIELDS) and block["outputs"]==refs[index],
                        "timed movement or logical output mismatch")
                steady.extend(samples[1:])
            groups[route].append((case, steady))
        results = {}
        for route in schedule:
            (forward, a), (reverse, b) = groups[route]
            require(forward["plans"]==reverse["plans"] and forward["placement"]==reverse["placement"],
                    "variant physical shape changed across reverse order")
            results[route] = dict(us_per_logical=median(a+b)/8000, forward_us=median(a)/8000,
                                  reverse_us=median(b)/8000, warm_samples=len(a+b),
                                  launches_per_logical=sum(map(len,forward["plans"].values())),
                                  physical_MNK={pd:[[i,j,g*32] for i,j,g,_,_ in shapes]
                                                for pd,shapes in forward["plans"].items()})
        outputs[kind] = dict(logical=dict(m=m,k=k,output_widths=widths), activation_bits=MODE_BITS[mode][0],
                             weight_bits=MODE_BITS[mode][1], scale=scale, variants=results)
    return outputs


def queue_delta(case):
    pattern = re.compile(rb"^tq([0-7]) : NORMAL / 0 / 0 / (\d+) / \d+ / \d+ / \d+\s*$", re.M)

    def queues(snapshot):
        rows = []
        for pd, content in enumerate(snapshot["tqinfo_b64"]):
            numbers = [(int(i),int(v)) for i,v in pattern.findall(b64decode(content,validate=True))]
            counts = [v for _,v in numbers]
            require([i for i,_ in numbers]==list(range(8)) and counts==snapshot["devices"][str(pd)]["issued_by_queue"],
                    "queue bytes and snapshot disagree")
            rows.append(counts)
        return rows

    deltas = [[b-a for a,b in zip(start,end,strict=True)]
              for start,end in zip(queues(case["pre"]),queues(case["post"]),strict=True)]
    require(all(integers(pd) for pd in deltas) and [sum(pd) for pd in deltas]==case["delta"]==case["request"]["expected"],
            "raw, observed and expected queue deltas disagree")
    return deltas


def export_windows(work):
    windows = []
    identity = None
    for kind in SCHEDULES:
        folder = work/"evidence"/("uni10"+kind)
        manifest = json.loads((folder/"manifest.json").read_bytes())
        receipt = json.loads((folder/"receipt.json").read_bytes())
        pins = manifest["sha256"]
        require(receipt["passed"] is True and all(receipt["files"][key]==value for key,value in pins.items()),
                "controller input identity")
        current = [receipt["first"][key] for key in ("hostname","boot_id","pci","sdk","driver_srcversion","device_files")]
        require(identity is None or current==identity, "device or SDK changed between windows")
        identity = current

        def load(key):
            digest = pins[key]
            blob = (work/"inputs"/digest).read_bytes()
            require(sha256(blob).hexdigest()==digest, "archived input bytes mismatch")
            return blob

        bundle = "bundles/"+kind+"/"
        plan = json.loads(load(bundle+"plan.json"))
        require(len(plan["inputs"])==2 and len(set(plan["inputs"]))==2, "independent activation input inventory")
        payloads = plan["inputs"]+[weight["file"] for weight in plan["weights"]]
        blobs = {name:load(bundle+name) for name in payloads}
        require(all(pins[bundle+name]==plan["sha256"][name]==sha256(blob).hexdigest() for name,blob in blobs.items()),
                "plan activation or weight identity")
        x0,x1 = (blobs[name] for name in plan["inputs"])
        require(x0!=x1 and len(x0)==len(x1)==plan["m"]*plan["k"], "logical activation extent or duplicate input bytes")
        modes = {weight["mode"] for weight in plan["weights"]}
        require(len(modes)==1, "unexpected mixed mode")
        refs = plan["references"]
        reference_ids = {digest:i for i,digest in enumerate(dict.fromkeys(d for row in refs for d in row))}
        require(all(re.fullmatch("[0-9a-f]{64}",d) for d in reference_ids), "malformed reference SHA")
        expected = {f"input{i}/result{j}/y.bin":digest for i,row in enumerate(refs) for j,digest in enumerate(row)}
        bench = load("src/examples/packed/bench.py").decode("utf-8")
        graph = load("src/compiler/v04/packed_graph.py").decode("utf-8")
        owner = load("src/runtime/packed.py").decode("utf-8")
        require("return launches * repeats + tuple(s[-1] for s in streams)" in graph and
                "self.commands = join_streams(streams, self.repeats)" in owner and
                "self.native.execute(self.commands)" in owner and
                "s.run()\n                samples.append(clock() - begin)" in bench and
                "outputs = s.outputs()\n            download" in bench and "s.verify_storage()" in bench,
                "retained source differs from the resident timed replay contract")
        cases = []
        for request, raw in zip(manifest["requests"],receipt["cases"],strict=True):
            require(raw["request"]==request and raw["passed"] is True and raw["rc"]==0 and
                    request["success"] in raw["stdout"] and raw["readback"]==request["gold"]==expected,
                    "manifest order, final guards or controller readback")
            argv = request["argv"]
            runtime_argv = raw["args"]
            resolved = [arg.replace("@ROOT@",manifest["root"]).replace("@NATIVE@",receipt["files"]["lib/libk2rt-v04-native.so"])
                        for arg in argv]
            require(runtime_argv==resolved, "substituted runtime arguments")

            def option(arguments, name):
                return arguments[arguments.index("--"+name)+1]

            opts = {key:option(argv,key) for key in ("pd","strategy","memory","repeats","samples")}
            require(option(argv,"bundle")=="@ROOT@/"+bundle+"plan.json" and opts["repeats"]=="8" and
                    opts["samples"]=="6",
                    "delivered runtime options differ from manifest")
            pd,strategy,memory = (opts[key] for key in ("pd","strategy","memory"))
            route = ("panel" if "--panel" in argv else "separate" if "--separate" in argv else
                     "stripe" if strategy=="stripe" else "single" if pd=="0" else memory)
            metrics = json.loads(raw["logs"]["metrics.json"])
            blocks = []
            for index, row in enumerate(metrics["rows"]):
                counter = row["counters"]
                require(row["outputs"]==refs[index] and row["read_ns"]>0 and
                        (row["update_ns"] is None if index==0 else row["update_ns"]>0), "activation update or output reference")
                blocks.append(dict(samples_ns=row["samples_ns"],launches=counter["launches"],attempts=counter["launch_attempts"],
                                   waits=counter["waits"],untimed_only=[counter[k] for k in ZERO_FIELDS],
                                   outputs=[reference_ids[d] for d in row["outputs"]]))
            totals = metrics["totals"]
            require(all(totals[total]==sum(row[key] for row in blocks) for total,key in
                        (("launches","launches"),("launch_attempts","attempts"),("waits","waits"))) and
                    not any(totals[key] for key in ("failed","ambiguous_mask","pending_mask")), "reported totals or pending work")
            placements = metrics["placement"]
            cases.append(dict(route=route,plans=metrics["plans"],queues=queue_delta(raw),blocks=blocks,
                              placement=[[int(placements[pd]["control"]),int(placements[pd]["shadow"])]
                                         for pd in sorted(placements)]))
        windows.append(dict(kind=kind,m=plan["m"],k=plan["k"],widths=[w["n"] for w in plan["weights"]],
                            mode=modes.pop(),scale=plan["scale_dtype"],
                            references=[[reference_ids[d] for d in row] for row in refs],cases=cases))
    return dict(schema=1,scope="resident-graph-terminal-wait",repeats=8,samples_per_input=6,
                zero_fields=list(ZERO_FIELDS),windows=windows)


def self_test(document):
    clean = replay(document)
    bad = deepcopy(document)
    bad["windows"][0]["cases"][0]["blocks"][0]["samples_ns"][0] *= 100
    require(replay(bad)==clean, "first sample affected the warm result")
    for path,value in ((["blocks",0,"waits"],3),(["blocks",0,"untimed_only",0],1),
                       (["queues",0,0],999),(["blocks",0,"outputs",0],999),(["route"],"single"),
                       (["plans","0",0,2],31)):
        bad = deepcopy(document)
        parent = bad["windows"][0]["cases"][0]
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f"negative control did not reject {path}")


def table(result):
    headers = ("panel","separate","single","auto","shadow","hbm","stripe")
    print("| Workload | "+" | ".join(headers)+" |")
    print("| --- |"+" ---: |"*len(headers))
    for name, row in result.items():
        values = row["variants"]
        print("| "+name+" | "+" | ".join(f"{values[h]['us_per_logical']:.3f}" if h in values else "-" for h in headers)+" |")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--from-workspace",type=Path)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--table",action="store_true")
    options = parser.parse_args()
    if options.from_workspace:
        document = export_windows(options.from_workspace)
    else:
        raw = options.data.read_bytes()
        if options.data.resolve()==DATA:
            require(sha256(raw).hexdigest()==DATA_SHA256, "public evidence SHA-256 mismatch")
        document = json.loads(raw)
    result = replay(document)
    if options.self_test:
        self_test(document)
    if options.table:
        table(result)
    else:
        print(json.dumps(document if options.from_workspace else result,indent=2))


if __name__ == "__main__":
    main()
