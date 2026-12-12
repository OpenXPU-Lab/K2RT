"""Revalidate raw receipts, then report single requests and paired requests separately."""
from pathlib import Path
from statistics import median
from hashlib import sha256
import json
import sys
if __package__:
    from . import verify,verify_parallel
else:
    import verify
    import verify_parallel


def summarize(folder):
    path=Path(folder)
    meta=json.loads((path/"receipt.json").read_bytes())
    profile,stage=meta["profile"],meta["stage"]
    if stage not in ("run","burst"):
        raise ValueError("expected a complete measurement")
    multi=profile in ("shared","replicas","fixed","adaptive","eager","background")
    module=verify_parallel if multi else verify
    q=module.verify(path,profile,stage)
    before=q["before"] if multi else [q["before"]]
    setup=[item["load"] for item in before]
    events=[]
    latencies=[]
    windows=[]
    cpu=[]
    for wave in q["rounds"]:
        if multi:
            windows.append(max(t["end_ns"] for t in wave)-min(t["begin_ns"] for t in wave))
            latencies.extend(t["end_ns"]-t["begin_ns"] for t in wave)
            events.extend(t["receipt"] for t in wave)
        else:
            windows.append(wave["ort_ns"])
            latencies.append(wave["ort_ns"])
            cpu.append(wave["cpu_ns"])
            events.append(wave["receipt"])
    paired=len(events)
    for item in q.get("tail",[]):
        windows.append(item["end_ns"]-item["begin_ns"])
        latencies.append(windows[-1])
        events.append(item["receipt"])
    result={key:q[key] for key in ("profile","stage","rows","calls","correct","score_sha256","converted",
                                   "create_ns","close_gc_ns")}
    if q.get("prefix"):
        pre=q["prefix"]
        owner=pre["receipt"]["owners"][0]
        payload=(path/"y.bin").read_bytes()
        result.update(prefix_ns=pre["end_ns"]-pre["begin_ns"],prefix_pd=pre["receipt"]["owners"][0]["pd"],
                      prefix_rows=pre["rows"],prefix_correct=122,wave_owners=q["wave_owners"],
                      prefix_h2d=owner["h2d_bytes"],prefix_d2h=owner["d2h_bytes"],
                      prefix_score_sha256=sha256(payload[:128*40]).hexdigest(),
                      score_with_prefix_sha256=result["score_sha256"],
                      score_sha256=sha256(payload[128*40:]).hexdigest(),
                      post_first_wave_ns=sum(windows[1:]),
                      session_launches_by_pd={s["latest"]["owners"][0]["pd"]:s["latest"]["owners"][0]["launches"]
                                              for s in q["after"]})
        if profile=="adaptive":
            growth=q["wave_owners"].index(2)
            result.update(growth_wave=growth+1,growth_wall_ns=windows[growth],
                          post_growth_waves=len(windows)-growth-1,post_growth_wall_ns=sum(windows[growth+1:]))
        # The separately reported serial prefix is outside the paired benchmark.
        result["rows"]-=pre["rows"]
        result["calls"]-=1
        result["correct"]-=122
        result.update(request_latencies_ns=latencies,wall_intervals_ns=windows,
                      schedule_pds=[e["owners"][0]["pd"] for e in events])
        schedule=q["rounds"]+[[item] for item in q.get("tail",[])]
        # Include Python validation and submission gaps in the continuous span.
        span=max(x["end_ns"] for x in schedule[-1])-min(x["begin_ns"] for x in schedule[0])
        result.update(continuous_span_ns=span,continuous_requests_per_s=len(events)*1e9/span)
        start=8 if stage=="run" else 1
        suffix=[item for wave in schedule[start:] for item in wave]
        result.update(suffix_first_interval=start+1,suffix_requests=len(suffix),
                      suffix_wall_ns=sum(windows[start:]),
                      suffix_requests_per_s=len(suffix)*1e9/sum(windows[start:]))
        if "growth" in q:
            g=q["growth"]
            result.update(contentions=g["episodes"],builder_queue_ns=g["begin_ns"]-g["trigger_ns"],
                          builder_ns=g["end_ns"]-g["begin_ns"])
            if g["status"]==1:
                trigger=next(i for i,w in enumerate(schedule)
                             if min(r["begin_ns"] for r in w)<=g["trigger_ns"]<=max(r["end_ns"] for r in w))
                settled=next((i for i,w in enumerate(schedule)
                              if min(r["begin_ns"] for r in w)>=g["end_ns"]),len(schedule))
                stable=sum(windows[settled:])
                result.update(growth_wave=trigger+1,first_replica_wave=next(i+1 for i,w in enumerate(schedule)
                              if any(t["receipt"]["owners"][0]["pd"]==0 for t in w)),
                              post_growth_waves=len(schedule)-settled,post_growth_wall_ns=stable,
                              post_growth_requests_per_s=2*(len(schedule)-settled)*1e9/stable if stable else None)
    result.update(concurrent_requests=2 if multi else 1,wall_ns=sum(windows),
                  first_wave_ns=windows[0],median_request_ns=median(latencies),
                  samples_per_s=result["rows"]*1e9/sum(windows),requests_per_s=result["calls"]*1e9/sum(windows),
                  card_ns_sum=sum(t["end_ns"]-t["begin_ns"] for t in events),
                  load_ns_sum=sum(t["end_ns"]-t["begin_ns"] for t in setup),
                  merge_copy_ns_sum=sum(t["end_ns"]-t["gather_ns"] for t in events),
                  cpu_ort_ns=sum(cpu) if cpu else None)
    owners={}
    for r in setup:
        for o,s in zip(r["owners"],r["plan"]["shards"]):
            pd=o["pd"]
            jobs=[a for e in events for a in e["owners"] if a["pd"]==pd]
            owners[pd]=dict(pid=o["pid"],stream=o["stream"],generation=o["generation"],
                            m=s["m"],n=s["n"],n0=s["n0"],weight_bytes=s["w_bytes"],
                            capacity=o["capacity"],peak_bytes=o["peak_bytes"],pinned_bytes=o["pinned_bytes"],
                            backing_allocs=o["backing_allocs"],setup_h2d=o["h2d_bytes"],
                            weight_and_scale_setup_ns=o["upload_end"]-o["upload_begin"],
                            run_h2d=sum(a["h2d_bytes"] for a in jobs),run_d2h=sum(a["d2h_bytes"] for a in jobs),
                            launches=len(jobs),compute_wait_ns=sum(a["compute_end"]-a["compute_begin"] for a in jobs))
    result["owners"]=owners
    for key in ("setup_h2d","run_h2d","run_d2h","capacity","peak_bytes","pinned_bytes","launches"):
        result[key]=sum(o[key] for o in owners.values())
    # Intersection of two host-observed intervals. No device clock involved.
    if len(owners)==2:
        def overlapping(pair):
            return max(0,min(x[1] for x in pair)-max(x[0] for x in pair))
        groups=[events[i:i+2] for i in range(0,paired,2)] if multi else [[t] for t in events]
        pairs=[[o for t in group for o in t["owners"]] for group in groups]
        pairs=[pair for pair in pairs if len({o["pd"] for o in pair})==2]
        for name,start,end in (("fc","compute_begin","compute_end"),("worker","upload_begin","download_end")):
            deltas=[overlapping([(o[start],o[end]) for o in pair]) for pair in pairs]
            result[name+"_window_overlap_ns"]=sum(deltas)
            result[name+"_overlapping_pairs"]=sum(t>0 for t in deltas)
    return result


if __name__=="__main__":
    print(json.dumps([summarize(p) for p in sys.argv[1:]],indent=2))
