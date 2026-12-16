# SPDX-License-Identifier: Apache-2.0
"""Recompute the observed model ledger from the portable run records."""
import hashlib
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(value, reason):
    if not value:
        raise ValueError(reason)


def verify(run):
    cases = list(run["cases"].values())
    for name, count, interval in (("prefill", "computed_prompt_tokens", "prefill_ms"),
                                  ("decode", "tpot_intervals", "decode_ms"),
                                  ("request", "sampled_tokens", "wall_ms")):
        value = 1000 * sum(v[count] for v in cases) / sum(v[interval] for v in cases)
        check(isclose(value, run["rates"][name]), name)
    rows = sum(run["rows"])
    counts = [run.get("m%d" % m, 0) for m in (4, 8, 16)]
    check(sum(m * n for m, n in zip((4, 8, 16), counts)) <= 8 * (rows - run["single"]),
          "routed group coverage")
    head = run["heads"]
    launches = 36 * rows - sum(k * n for k, n in zip((8, 20, 44), counts)) + 4 * head
    waits = 4 * (run["single"] + run["batches"]) + 2 * head
    tx = 8256 * rows + 16384 * head + run["h_repair_h2d"]
    rx = 60736 * rows + 993280 * head
    if "gdn" in run:
        gdn = run["gdn"]
        by_layer = run["by_layer"]
        check(set(map(int, by_layer)) == {i for i in range(40) if i % 4 != 3}, "GDN layers")
        for key, layer in by_layer.items():
            check(layer["pd"] == int(int(key) >= 22), "GDN domain")
            check(layer["rows"] == gdn["rows"] == layer["waits"], "GDN rows")
            check(9 * layer["rows"] <= layer["launches"] <= 13 * layer["rows"], "GDN chain")
        for field in ("calls", "launches", "waits", "tx", "rx", "wall_ns"):
            check(gdn[field] == sum(v[field] for v in by_layer.values()), field)
        check(gdn["tx"] + gdn.get("saved", 0) == gdn["rx"], "state reuse")
        launches += gdn["launches"]
        waits += gdn["waits"]
        tx += gdn["tx"]
        rx += gdn["rx"]
    if "hc" in run:
        hc = run["hc"]
        check(hc["calls"] == 120 * hc["groups"] + 2 * hc["cropped"], "HC coverage")
        check(hc["layers"] == (list(range(40)) if hc["groups"] else []), "HC layers")
        check(sum(hc["launches"]) == 6 * hc["calls"] and sum(hc["waits"]) == hc["calls"], "HC chains")
        launches += sum(hc["launches"])
        waits += sum(hc["waits"])
        tx += hc["h2d"]
        rx += hc["d2h"]
    if "shared_async" in run:
        async_log = run["shared_async"]
        jobs = async_log["timings"]
        check(len(jobs) == async_log["jobs"] == 23 * run["hc"]["groups"], "job count")
        check([j[0] for j in jobs] == async_log["layers"] * async_log["graph_count"], "job order")
        intersection = 0
        for i, (_, ticket, cpu, start, end) in enumerate(jobs):
            check(ticket == i + 1 and cpu > 0 and end > start, "job timing")
            intersection += max(0, min(cpu, end) - max(0, start))
        check(intersection == async_log["overlap_ns"], "shared overlap")
    if "hc_rows" in run:
        grouped = run["hc_rows"]
        submits, syncs = [0, 0], [0, 0]
        inputs = outputs = 0
        for layer, role, domain, n, chunks, calls in grouped["geometry"]:
            check(domain == int(layer >= 22) and 0 <= layer < 40 and role in (0, 1, 2), "HC location")
            check(2 <= n <= 4096 and chunks == (n+7)//8 and calls > 0, "HC row shape")
            submits[domain] += 6 * n * calls
            syncs[domain] += chunks * calls
            inputs += n * calls * (8192 if role == 2 else 32768)
            outputs += n * calls * (8192 if role == 2 else 8448)
        check(submits == grouped["launches"] and syncs == grouped["waits"], "HC row counters")
        check(inputs == grouped["h2d"] and outputs == grouped["d2h"], "HC row copies")
        launches += sum(submits)
        waits += sum(syncs)
        tx += inputs
        rx += outputs
    if "panels512" in run:
        q = run["panels512"]
        events = q["events"]
        rows = q["prefill_rows"]
        peaks = q["observed_peaks"]
        check(len(events) == 10 * (1 + len(rows)) and sum(rows) == 512, "QSA request rows")
        check(len(peaks) == len(rows) and 128 < max(peaks) <= 512, "QSA visibility")
        for i, width in enumerate([2] + rows):
            block = events[10*i:10*i+10]
            check([item["layer"] for item in block] == list(range(3, 40, 4)), "QSA callback order")
            check(max(item["visible_peak"] for item in block) == ([2]+peaks)[i], "QSA peak")
            for item in block:
                n = item["panels"]
                tiles = (width + 7) // 8
                chunks = (item["visible_peak"] + 31) // 32
                kept = n - tiles if q["retain"] else 0
                check(item["rows"] == width and 1 <= width <= 32, "QSA query width")
                check(1 <= chunks <= 16 and max(tiles, chunks) <= n <= tiles*chunks, "QSA panels")
                check(item["retained"] == kept and item["h2d"] == 427776*n - 131840*kept, "retained Q")
                check(item["d2h"] == 163840*n and item["launches"] == 3*n, "QSA dispatch")
                check(item["waits"] == (n if q["ordered"] else 3*n), "QSA physical waits")
                launches += 3*n
                waits += item["waits"]
                tx += item["h2d"]
                rx += item["d2h"]
        for field in ("panels", "launches", "waits", "h2d", "d2h", "retained"):
            check(sum(r[field] for r in events) == q["totals"][field], field)
    if "qsa" in run:
        qsa = run["qsa"]
        panels = 0
        fences = 0
        check({v["layer"] for v in qsa["events"]} == set(range(3, 40, 4)), "QSA layers")
        for item in qsa["events"]:
            n = item.get("panels", 1)
            if "visible_peak" in item:
                check(1 <= item["rows"] <= (32 if "qsa_prefill" in run else 8) and
                      n == ((item["rows"]+7)//8) * ((item["visible_peak"]+31)//32),
                      "QSA panel width")
            k = 1 if "logical_waits" in item else 3
            check(item["launches"] == 3*n and item["waits"] == k*n, "QSA kernels")
            fences += item["waits"] * item["count"]
            panels += n * item["count"]
        check(qsa["launches"] == [3 * panels, 0] and qsa["waits"] == [fences, 0], "QSA placement")
        check(qsa["h2d"] == [427776 * panels, 0] and qsa["d2h"] == [163840 * panels, 0], "QSA traffic")
        if "qsa_prefill" in run:
            p = run["qsa_prefill"]
            request = run["qsa_request"]
            check(p["layers"] == 10 and sum(p["rows"]) == request["computed_prompt_tokens"], "prompt")
            check(len(p["rows"]) == len(p["visible_peaks"]), "visible coverage")
            calculated = sum(((m+7)//8) * ((n+31)//32) for m, n in zip(p["rows"], p["visible_peaks"]))
            check(calculated * 10 == p["panels"] == panels - p["warmup"]["panels"], "prefill")
        launches += 3 * panels
        waits += fences
        tx += sum(qsa["h2d"])
        rx += sum(qsa["d2h"])
        # Fallback records are emitted at graph construction, including reserve.
        if "gdn" in run:
            total = run["gdn"]["calls"] // 3
            used = sum(v["count"] for v in qsa["events"])
            check(total >= used, "QSA overcount")
    check(len(run["queues"]) == 2 and all(len(q) == 8 and min(q) >= 0 for q in run["queues"]), "queues")
    check(launches == run["submissions"] == sum(map(sum, run["queues"])), "physical submissions")
    check(waits == run["waits"], "waits")
    check(tx == run["hot_h2d"] and rx == run["hot_d2h"], "hot traffic")


def main():
    for part in ("hc", "qsa", "strict"):
        for row in (HERE / part / "SHA256SUMS").read_text().splitlines():
            expected, name = row.split(None, 1)
            check(hashlib.sha256((HERE / part / name).read_bytes()).hexdigest() == expected, name)
    data = json.loads((HERE / "runs.json").read_bytes())
    for run in data.values():
        verify(run)
    a, b = data["m43unif01"], data["m43unif02"]
    for name, case in a["cases"].items():
        check(case["sample_sha256"] == b["cases"][name]["sample_sha256"], name)
    check(a["submissions"] - b["submissions"] == sum(a["hc"]["launches"]), "HC delta")
    for control, test in (("m43retroff","m43retron"), ("m43hcrowsctl","m43hcrowsb"),
                          ("m43shsync","m43shasync"), ("m43capb2","m43capn10"),
                          ("m43unif01","m43ord01")):
        x, y = data[control], data[test]
        check(x["cases"].keys() == y["cases"].keys(), test)
        for case, v in x["cases"].items():
            check(v["sample_sha256"] == y["cases"][case]["sample_sha256"], (test, case))
    for name, expected in (("ladder/ctx128-reuse",96), ("ladder/ctx512-reuse",480)):
        cold, reuse = (data[arm]["cases"][name] for arm in ("m43retroff","m43retron"))
        check(cold["reused_prompt_tokens"] == 0 and reuse["reused_prompt_tokens"] == expected, name)
    baseline, retained, ordered = [data[n] for n in ("m43q512base", "m43q512a", "m43q512o1")]
    for other in (retained, ordered):
        check(baseline["queues"] != [] and baseline["submissions"] == other["submissions"], "panel launch count")
        check(baseline["hot_d2h"] == other["hot_d2h"], "unchanged return path")
        for name, case in baseline["cases"].items():
            check(case["sample_sha256"] == other["cases"][name]["sample_sha256"], "512 sample sequence")
        check(baseline["hot_h2d"] - other["hot_h2d"] == 4950 * 131840, "512 input delta")
    check(baseline["waits"] == retained["waits"] == ordered["waits"] + 2 * 5610, "512 wait delta")
    print("Validated", len(data), "ledgers and the joint short pair")


if __name__ == "__main__":
    main()
