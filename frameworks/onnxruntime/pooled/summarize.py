"""Report each timing boundary separately for a verified, paired 15-batch run."""
from pathlib import Path
import json
import statistics
import sys
from verify import verify


def summarize(root):
    q=verify(root,"run")
    rows=q["rounds"]
    report=dict(calls=q["calls"],valid_rows=q["rows"],physical_rows=128*len(rows),
                accuracy=q["correct"]/q["rows"],session_create_ns=q["create_ns"],
                pd=q["pd"],pid=q["pid"],int8_macs=128*1024**2*len(rows),
                transfers={k:q["after"][k] for k in ("h2d_bytes","d2h_bytes","resident_hits","reused","requests")})
    for name,section in (("all",rows),("after_first",rows[1:])):
        metrics={}
        for field in ("cpu_ns","ort_ns","compute_wait_ns","outside_fc_ns"):
            values=[r["ort_ns"]-r["compute_wait_ns"] if field=="outside_fc_ns" else r[field] for r in section]
            metrics[field]={"total":sum(values),"median":statistics.median(values),"max":max(values)}
        metrics["converted_over_cpu"]=metrics["ort_ns"]["total"]/metrics["cpu_ns"]["total"]
        metrics["valid_rows"]=sum(r["rows"] for r in section)
        metrics["batches"]=len(section)
        report[name]=metrics
    return report


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2))
