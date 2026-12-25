"""Lower catalogued PTQ matrix projections. Does not implement model preprocessing."""
from pathlib import Path
import sys
from compiler_ir import parse, require

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"placement"))
from gguf_plan import plan


def projections(catalog, placement):
    original = plan(catalog, placement["tokens"], placement["capacity_bytes"],
                    placement["reserved_bytes"])
    original["arena_bytes"] = list(original["arena_bytes"])
    require(original == placement and original["fits"], "unmatched or over-capacity placement")
    fields = catalog["fields"]
    names = fields["prism.hadamard.weight_names"]
    axes = fields["prism.hadamard.sign_widths"]
    require(fields["prism.hadamard.axis"] == "input-last-dimension" and
            fields["prism.hadamard.inverse_weight_names"] == ["token_embd.weight"] and
            fields["prism.hadamard.block_size"] == 1024, "unrecognized activation contract")
    rows = {t["name"]:t for t in catalog["directory"]
            if t["type_id"] == 143 and t["name"] != "token_embd.weight"}
    require(len(rows) == len(names) and set(rows) == set(names), "projection set")
    require(set(axes) == {t["shape"][0] for t in rows.values()}, "input widths")
    sources, bindings = {}, []
    for slot in original["assignments"]:
        if slot["name"] not in rows:
            continue
        t = rows[slot["name"]]
        k, n = t["shape"]
        program = f"ptq_{n}x{k}"
        if program not in sources:
            xt, wt, yt = f"tensor<{k}xsi8>", f"tensor<{n}x{k//128}x28xui8>", f"tensor<{n}xf32>"
            sources[program] = f'''module {{
  func.func @{program}(%x: {xt}, %w: {wt}) -> {yt} {{
    %y = "k2rt.block_gemv"(%x, %w) {{
      format = "ptq1_0", layout = "row_group_le", scale = "finite_nonnegative_f16",
      activation = "signed_unit", dot = "i32", reduction = "ordered_f32_rne_mul_add"
    }} : ({xt}, {wt}) -> {yt}
    return %y : {yt}
  }}
}}
'''
            parse(sources[program])
        require(slot["bytes"] == n*(k//128)*28 and slot["offset"] % 64 == 0,
                "incompatible matrix extent")
        bindings.append(dict(slot, program=program,
                             file_offset=catalog["data_offset"]+t["offset"]))
    require(len(bindings) == len(rows), "missing binding")
    return sources, bindings
