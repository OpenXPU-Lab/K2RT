"""Stack a variable number of signed quantized projections before an integer head."""
from pathlib import Path
import argparse
import re

def network(depth):
    if depth not in range(3,9):
        raise ValueError("expected 3 to 8 hidden projections")
    src=(Path(__file__).resolve().parents[1]/"digits.mlir").read_text()
    before,body=src.split("    %empty = ",1)
    hidden,head=body.split("    %out = ",1)
    before=before.replace("%w1: tensor<64x64xi8>",", ".join(f"%p{j}: tensor<64x64xi8>" for j in range(depth)))
    # Keep all tensor operations visible to IREE. Each activation has a new SSA name.
    out=before
    for j in range(depth):
        values={"x":"%x" if j==0 else f"%h_{j-1}","w1":f"%p{j}","shift":"%shift",
                "zero":"%zero","one":"%one","min":"%min","max":"%max"}
        out+=re.sub(r"%(\w+)",lambda m:values.get(m[1],f"%{m[1]}_{j}"),"    %empty = "+hidden)
    return out+"    %out = "+head.replace("%h,",f"%h_{depth-1},")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("depth",type=int);p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(network(a.depth))
