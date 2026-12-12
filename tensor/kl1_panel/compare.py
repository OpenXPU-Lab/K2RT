"""Matched full-graph projection transfer ledger, byte-for-byte output comparison."""
from pathlib import Path
import sys
import json
import numpy as np

out, prior = map(Path,sys.argv[1:])
data = json.loads((out/"result.json").read_bytes())
results = []
for i,record in enumerate(data["calls"]):
    ledger = record["panel_dma_N_K_T_X_W_Y"]
    if len(ledger)!=295:
        raise ValueError("missing projection traffic")
    t = record["tokens"]
    x,w,y = (sum(row[idx] for row in ledger) for idx in (3,4,5))
    original_x = sum((n//8 if t>1 else (min(n//16,16) if k<=3072 else n//16))*k*t*4
                     for n,k,*_ in ledger)
    blob = f"call-{i:02d}.npz"
    words = 0
    with np.load(out/blob) as a, np.load(prior/blob) as b:
        for key in ("logits","layers","k0","v0"):
            if a[key].shape!=b[key].shape or a[key].tobytes()!=b[key].tobytes():
                raise ValueError(f"projection panel changed {i} {key}")
            words += a[key].size
    results.append(dict(t=t,p=record["past"],fp32_words_identical=words,
                        weights_read=w,output_write=y,reference_source_formula_x=original_x,
                        panel_source_counted_x=x,panel_read_bytes=w+x,reference_read_bytes=w+original_x))
summary = dict(scope="295 projections only; full panel host DMA byte counts vs frozen raw-Q8 source loop formula",
               actual_device_seconds=None,physical_hbm_bytes=None,rows=results)
(out/"traffic.json").write_text(json.dumps(summary,indent=2)+"\n")
print(results[:2])
