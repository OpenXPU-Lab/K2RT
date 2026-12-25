"""Reject malformed types, semantic drift and ambiguous SSA before lowering."""
from pathlib import Path
from compiler_ir import parse, arithmetic, validate_weights

here = Path(__file__).resolve().parent
source = (here / "gate.mlir").read_text()
gate, down, i4 = [parse((here / (name+".mlir")).read_text())
                  for name in ("gate", "down", "down_i4")]
assert (gate.rows,gate.k,gate.block) == (17408,5120,28)
assert (down.rows,down.k,i4.block) == (5120,17408,68)
assert parse(source.replace("17408x", "64x")).rows == 64
assert parse(source.replace("%input", "%a")).k == 5120
assert len({arithmetic(p) for p in (gate,down,i4)}) == 3
changes = [
    ("si8", "ui8"), ("ui8", "i8"), ("xf32", "xf16"),
    ("5120x", "?x"), ("5120x", "4096x"), ("17408x", "17407x"),
    ("17408xf32", "32xf32"), ("x28x", "x32x"), ("x40x", "x41x"),
    ("ptq1_0", "i4_le_pad2"), ("row_group_le", "group_row_le"),
    ("ordered_f32_rne_mul_add", "fma"), ("signed_unit", "scaled"),
    ("finite_nonnegative_f16", "bf16"), ("i32", "i16"),
    ("k2rt.block_gemv", "k2rt.other"), ('format =', 'extra = "x", format ='),
    ("%input, %weights", "%weights, %input"), ("return %result", "return %input"),
    ("return %result", "%v = arith.constant 0 : i32\n    return %result"),
    ("17408x", "4294967296x"), ("func.func", "func.func private"),
]
for old,new in changes:
    assert old in source
    try:
        parse(source.replace(old,new))
    except ValueError:
        continue
    raise AssertionError((old,new))
for p in (gate,i4):
    data = bytearray(p.slab_bytes)
    validate_weights(p,data)
    for offset in (-1,0,len(data)-p.block):
        for h in (0x8000,0xfc00,0x7c00,0x7e00):
            bad = bytearray(data)
            if offset < 0:
                bad.pop()
            else:
                bad[offset+p.scale:offset+p.scale+2] = h.to_bytes(2,"little")
            try:
                validate_weights(p,bad)
            except ValueError:
                continue
            raise AssertionError((offset,h))
bad = bytearray(i4.slab_bytes)
bad[-1] = 1
try:
    validate_weights(i4,bad)
except ValueError:
    pass
else:
    raise AssertionError("INT4 padding")
print("PASS MLIR positive variants, %d malformed programs and invalid weight buffers" % len(changes))
