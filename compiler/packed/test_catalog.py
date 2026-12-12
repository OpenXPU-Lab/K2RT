"""Exercise catalog import and reject changed placement, model or activation axes."""
import copy
import json
from pathlib import Path
import sys
from catalog_import import projections
from compiler_ir import parse

catalog, placement = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
sources, bindings = projections(catalog, placement)
assert len(sources) == 8 and len(bindings) == 401
assert len({b["name"] for b in bindings}) == 401
assert {b["pd"] for b in bindings} == {0,1}
for b in bindings:
    p = parse(sources[b["program"]])
    assert p.rows//32*p.slab_bytes == b["bytes"]
    assert b["offset"]+b["bytes"] <= placement["arena_bytes"][b["pd"]]
    if b["name"] == "blk.0.ffn_gate.weight":
        assert b["file_offset"] == 605245792 and p.k == 5120
for i in range(5):
    c, a = copy.deepcopy((catalog, placement))
    if i == 0:
        a["assignments"][1]["offset"] += 64
    if i == 1:
        c["fields"]["prism.hadamard.weight_names"].pop()
    if i == 2:
        c["fields"]["prism.hadamard.sign_widths"] = [5120]
    if i == 3:
        c["directory"][0]["type_id"] = 0
    if i == 4:
        c["header_sha256"] = "0"*64
    try:
        projections(c,a)
    except ValueError:
        continue
    raise AssertionError(i)
print("PASS 401 bound projections, 8 shapes, two PD arenas, 5 catalog or plan mutations")
