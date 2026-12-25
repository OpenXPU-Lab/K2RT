# SPDX-License-Identifier: Apache-2.0
"""Place a checked GGUF directory and Q8_0 cache into two PD arenas."""
from argparse import ArgumentParser
import json
from pathlib import Path

if not __package__:
    # Keep direct execution and the original directory-level import working.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from compiler.placement.capacity import align, capacity_plan, positive
from frameworks.ggml.placement_fields import storage


def plan(catalog,tokens,capacities,reserves,page_tokens=256):
    return capacity_plan(storage(catalog,tokens,page_tokens),capacities,reserves)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("tokens",type=int)
    p.add_argument("--capacities",nargs=2,type=int,required=True)
    p.add_argument("--reserve",nargs=2,type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=plan(json.loads(a.catalog.read_bytes()),a.tokens,a.capacities,a.reserve)
    a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
