# SPDX-License-Identifier: Apache-2.0
"""Offline selection of complete MAIN46 deployment recipes."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from compiler.v04.residency import Stage, serial_layout
MAIN = HERE.parents[1]
ROUTED = (7, 15, 16, 19, 20, 21, 23, 24, 25, 27, 29, 30, 31, 32, 36, 38, 39)
ATTENTION = tuple(range(3, 40, 4))
ARTIFACTS = ("engine", "cpu_backend", "provider", "native_runtime", "provider_config", "model_receipt", "typed_plan")
ID = re.compile("[0-9a-f]{64}")
COMMON = ("K2RT46_GDN_CACHE_UPLOAD", "K2RT46_QSA_DIRECT", "K2RT46_QSA_DIRECT_CHUNKS")


@dataclass(frozen=True)
class Recipe:
    ledger: str | None
    rows: int
    keys: int
    slots: tuple[int, int] | None
    cap: int
    recurrent: bool
    qsa: bool
    hc: bool
    environment: tuple[str, ...] = ()
    pairing: tuple[str, str] | None = None
    panel512: bool = False
    lane302: bool = False


TILES = COMMON + ("K2RT46_HC_SHARED", "K2RT46_QSA_DIRECT_WIDE",
                  "K2RT46_QSA_DIRECT_512", "K2RT46_QSA_TILE_STREAM")

RECIPES = {
    "lane-batch-512": Recipe("m43q512lpbatch", 32, 512, (43, 41), 56, True, True, True,
                             TILES + ("K2RT46_GDN_CACHE_BATCH",), ("m43q512lptoken", "m43q512lpbatch"),
                             panel512=True, lane302=True),
    "ordered-512": Recipe("m43q512o1", 32, 512, (42, 40), 56, True, True, True, TILES, panel512=True),
    "lane-512": Recipe("m43q512l1", 32, 512, (43, 41), 56, True, True, True, TILES,
                       panel512=True, lane302=True),
    "rollback": Recipe(None, 8, 0, None, 32, False, False, False),
    "wide": Recipe("m43widea", 16, 0, (18, 18), 32, False, False, False),
    "joint-gdn": Recipe("m43gdnd", 8, 0, (29, 29), 32, True, False, False),
    "joint-cache": Recipe("m43capb2", 8, 0, (29, 29), 32, True, False, False, COMMON[:1],
                         ("m43gdnd", "m43capb2")),
    "unified-cpu-hc": Recipe("m43unif02", 4, 37, (36, 34), 56, True, True, False, COMMON),
    "unified": Recipe("m43unif01", 4, 37, (42, 40), 56, True, True, True,
                      COMMON + ("K2RT46_HC_SHARED",), ("m43unif02", "m43unif01")),
    "unified-ordered": Recipe("m43ord01", 4, 37, (42, 40), 56, True, True, True,
                              COMMON + ("K2RT46_HC_SHARED",)),
    "unified-async": Recipe("m43shasync", 4, 37, (42, 40), 56, True, True, True,
                            COMMON + ("K2RT46_HC_SHARED", "K2RT46_SHARED_ASYNC"),
                            ("m43shsync", "m43shasync")),
}
DIAGNOSTIC = {"wide-qsa": "m43qpf02", "normal10": "m43capn10", "multirow-hc": "m43hcrowsb"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def uint(value):
    return type(value) is int and value >= 0


def read_json(path):
    return json.loads(path.read_bytes())


def inputs(main):
    return read_json(main/"unified/runs.json"), read_json(main/"native/gdn/images.json")


def plan_file(main, lane):
    return main / ("native/selector/lane302.json" if lane else "native/gdn/images.json")


def inv_typed_plan(main, lane=False):
    return sha256(plan_file(main, lane).read_bytes()).hexdigest()


def lane_schedule(main, run, original):
    table = read_json(plan_file(main, True))
    need(len(table["programs"]) == 19, "program count")
    for x, ref in zip(table["layers"], original["layers"], strict=True):
        need(all(x[k] == ref[k] for k in ("layer", "pd", "shape")), "GDN input contract")
        item = run["by_layer"][str(x["layer"])]
        need(len(x["commands"]) * item["rows"] == item["launches"] and
             all(op in table["programs"] for op in x["commands"]), "measured command inventory")
        if x["layer"] in (8, 17):
            need(x["commands"][:4] == ["lane_encode", "probe", "probe", "lane_fold"], "lane scope")
    need(sum(len(x["commands"]) for x in table["layers"]) == 302, "GDN row")
    return table


def cost(run):
    samples = run["cases"].values()
    wall = math.fsum(row["wall_ms"] for row in samples)
    need(wall > 0 and math.isfinite(wall), "invalid full request time")
    sampled = sum(row["sampled_tokens"] for row in run["cases"].values())
    return {"cases": list(run["cases"]), "sampled_tokens": sampled, "wall_ms": wall,
            "request_tokens_per_second": 1000*sampled/wall}


def same_workload(before, after):
    def tags(run):
        return {name: tuple(row[k] for k in ("prompt_tokens", "computed_prompt_tokens",
                    "reused_prompt_tokens", "sampled_tokens", "sample_sha256"))
                for name, row in run["cases"].items()}
    return bool(before["cases"]) and tags(before) == tags(after)


def layouts(typed):
    """Validate the sealed GDN arena high-water marks via residency.Stage."""
    arenas = typed["arena_bytes"]
    layers = typed["layers"]
    need(len(layers) == 30 and [x["layer"] for x in layers] ==
         [layer for layer in range(40) if layer not in ATTENTION], "typed recurrence coverage")
    stages = []
    for pd, sizes in enumerate(arenas):
        group = [row for row in layers if row["pd"] == pd]
        need(all((row["layer"] < 22) == (pd == 0) for row in group), "typed PD split")
        need(group[0]["base"] == [0, 0, 0], "nonzero typed arena start")
        for idx, row in enumerate(group):
            need(row["base"][2] == 0 and all(uint(n) and n % 256 == 0 for n in row["base"]), "typed alignment")
            end = group[idx+1]["base"][:2] if idx+1 < len(group) else sizes[:2]
            weights, state = (n - base for n, base in zip(end, row["base"]))
            need(weights > 0 and state == 4392960, "typed lifetime")
            stages.append(Stage(row["layer"], pd, weights, state, sizes[2]))
    # Actual GDN keeps three arenas per PD. Do not substitute merged bindings.
    layout = serial_layout(stages, tuple(map(sum, arenas)))
    need(layout.required == tuple((sum(s)+255)&~255 for s in arenas), "typed arena extent")
    return {"arena_bytes": arenas, "serial_upper_bound": layout.required}


def lower_layers(recipe, typed, request):
    gdn = {row["layer"]: row for row in typed["layers"]}
    rows, keys = request["rows"], request["visible_keys"]
    native_qsa = recipe.qsa and rows <= recipe.rows and keys <= recipe.keys
    result = []
    for layer in range(40):
        pd = int(layer >= 22)
        item = {"layer": layer, "pd": pd, "routed": "iq3_s_wsd" if layer in ROUTED else "cpu",
                "hc_pre": "device" if recipe.hc and rows == 1 else "cpu",
                "hc_post": "cpu", "shared": "device" if recipe.hc and rows == 1 else "cpu"}
        item["routed_abi"] = "k2rt46_top8_rows_v1" if layer in ROUTED else None
        if layer in gdn:
            item["attention"] = "cpu"
            item["recurrent"] = {"abi": "k2rt46_gdn_v1", "shape": gdn[layer]["shape"]} if recipe.recurrent else "cpu"
            if recipe.lane302:
                item["recurrent"].update(commands=gdn[layer]["commands"], base=gdn[layer]["base"])
        else:
            item.update(attention={"abi": "k2rt46_qsa_tile_v1" if recipe.panel512 else "k2rt46_qsa_direct_v1", "pd": 0}
                        if native_qsa else "cpu", recurrent=None)
        result.append(item)
    return result


def select(spec, main=MAIN):
    runs, typed = inputs(main)
    need(set(spec) == {"request", "inventories", "recipe"}, "unexpected policy option")
    request = spec["request"]
    need(set(request) == {"rows", "visible_keys", "physical_slots", "strict_retrieval", "workload",
                          "native_numeric_admitted"}, "request fields")
    need(all(uint(request[k]) for k in ("rows", "visible_keys", "physical_slots")) and
         1 <= request["rows"] <= 32 and request["visible_keys"] <= request["physical_slots"], "row/KV contract")
    need(type(request["strict_retrieval"]) is bool and type(request["native_numeric_admitted"]) is bool, "numeric gate")
    need(request["workload"] in ("unspecified", "paired-short-fixture"), "workload identity")
    target = spec["recipe"]
    need(target in RECIPES or target in ("auto", "joint-auto", "cpu"), "unknown or diagnostic-only recipe")
    inventories = spec["inventories"]
    need(type(inventories) is dict and set(inventories) <= set(RECIPES), "unsupported artifact mix")
    def cpu(reason):
        return {"schema":1, "recipe":"cpu", "engine_arm":"cpu", "rowwise":False, "layers":[],
                "graph_flags":{}, "native_entry":None, "artifacts":None,
                "limits":{"programs":[0,0], "resident_hbm":[0,0]},
                "operators":[{"layer":i, "routed":"cpu", "attention":"cpu", "recurrent":"cpu",
                              "hc_pre":"cpu", "hc_post":"cpu", "shared":"cpu"} for i in range(40)],
                "numerical":{"strict_qualification":False, "reason":reason},
                "cost":{"score":None, "ranking":"CPU default; no matched full-request price"}}
    if target == "cpu":
        return cpu("explicit CPU arm")
    if target == "auto" and (request["strict_retrieval"] or not request["native_numeric_admitted"]):
        return cpu("native numerical or strict retrieval gate unavailable")
    if target == "auto" and ("rollback" not in inventories or request["rows"] > RECIPES["rollback"].rows):
        return cpu("rollback is unavailable for the requested rows")
    chosen, reasons = None, {}
    if target == "auto":
        options = ("rollback",)  # No comparable complete measurement qualifies an automatic upgrade.
    elif target == "joint-auto":
        need(request["workload"] == "paired-short-fixture", "no matching cost boundary")
        left,right = (runs[arm] for arm in RECIPES["joint-cache"].pairing)
        need(same_workload(left,right), "comparison outputs or request boundaries differ")
        if "joint-cache" in inventories and cost(right)["wall_ms"] < cost(left)["wall_ms"]:
            options = ("joint-cache", "joint-gdn")
        else:
            options = ("joint-gdn",)
    else:
        options = (target,)
    for name in options:
        r = RECIPES[name]
        inventory = inventories.get(name)
        if inventory is None and target == "joint-auto":
            continue
        need(inventory is not None, f"no admitted artifact inventory for {name}")
        need(set(inventory) == set(ARTIFACTS) | {"loaded_slots",
                                "free_slots", "usable_hbm", "resident_hbm", "admitted"}, "inventory fields")
        need(inventory["admitted"] is True and
             all(type(inventory[k]) is str and ID.fullmatch(inventory[k])
                 for k in ARTIFACTS), "owner artifact admission")
        for key in ("loaded_slots", "free_slots", "usable_hbm", "resident_hbm"):
            pair = inventory[key]
            need(type(pair) is list and len(pair) == 2 and all(uint(n) for n in pair), f"invalid {key}")
        slots = inventory["loaded_slots"]
        need(all(0 < n <= r.cap for n in slots) and (r.slots is None or tuple(slots) == r.slots), "program handle inventory")
        if any(n > free for n,free in zip(slots,inventory["free_slots"])):
            if target == "auto":
                return cpu("rollback program handle limit")
            if target == "joint-auto":
                continue
            raise ValueError("program handle limit")
        run = runs.get(r.ledger)
        peak = run["hbm_sample_peak"] if run else [3134849024, 5431230464]
        if any(max(need_bytes, measured) > have for need_bytes,measured,have in
               zip(inventory["resident_hbm"],peak,inventory["usable_hbm"])):
            if target == "auto":
                return cpu("rollback HBM limit")
            if target == "joint-auto":
                continue
            raise ValueError("HBM inventory")
        need(request["native_numeric_admitted"], "native numeric gate")
        need(not request["strict_retrieval"], "no strict retrieval qualification")
        if r.lane302:
            typed = lane_schedule(main, run, typed)
        if r.recurrent:
            need(inv_typed_plan(main, r.lane302) == inventory["typed_plan"], "typed plan digest")
        if r.qsa:
            need(request["rows"] <= r.rows and 0 < request["visible_keys"] <= r.keys
                 and request["physical_slots"] in ((256, 512) if r.panel512 else (256,)), "QSA outside sealed graph range")
            need(any((e["rows"],e["visible_peak"],e["physical_keys"]) ==
                 (request["rows"],request["visible_keys"],request["physical_slots"])
                 for e in run["panels512" if r.panel512 else "qsa"]["events"]), "unobserved QSA row/KV combination")
        else:
            need(request["rows"] <= r.rows, "rows outside reviewed route")
        chosen = (name, r, inventory, run, peak)
        break
    if chosen is None:
        return cpu("no compared joint recipe fits the admitted inventory")
    name, r, inv, run, peak = chosen
    measured = cost(run) if run else None
    if r.pairing:
        left,right = (runs[arm] for arm in r.pairing)
        need(same_workload(left,right), "comparison outputs or request boundaries differ")
        reasons["observed_pair"] = [cost(left), cost(right)]
    return {"schema": 1, "recipe": name, "engine_arm": "hybrid", "graph_flags": {k:"1" for k in r.environment},
            "rowwise": True, "layers": list(ROUTED),
            "native_entry": {"layers_csv": ",".join(map(str, ROUTED)), "rowwise": True,
                "gdn": "k2rt46_gdn_v1" if r.recurrent else None,
                "qsa": ("k2rt46_qsa_tile_v1" if r.panel512 else "k2rt46_qsa_direct_v1") if r.qsa else None,
                "head": "k2rt44_head_v1", "shared": "k2rt46_hc_shared_host_v1" if r.hc else None},
            "artifacts": {k:inv[k] for k in ARTIFACTS},
            "limits": {"prefill_rows": r.rows, "qsa_visible_keys": r.keys,
                       "qsa_physical_slots": request["physical_slots"] if r.qsa else None,
                       "observed_hbm": peak, "resident_hbm": inv["resident_hbm"], "programs": inv["loaded_slots"],
                       "program_cap": r.cap, "state": layouts(typed) if r.recurrent else None},
            "operators": lower_layers(r,typed,request),
            "numerical": {"strict_qualification": False, "fallback": "select rollback before launch",
                          "post_submit": "retire on failure; no stateful retry"},
            "cost": {"observed_fixture": measured, "score": measured["wall_ms"] if target == "joint-auto" else None,
                     "ranking": "matched full-request wall time" if target == "joint-auto" else
                     "fixed explicit recipe" if target != "auto"
                     else "rollback; no admitted same-boundary full-request comparison", **reasons}}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    args=p.parse_args()
    print(json.dumps(select(read_json(args.request)), indent=2))
