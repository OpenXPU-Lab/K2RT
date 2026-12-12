"""Verify substitutions and reject planner drift using freshly compiled Stream IR."""
import sys
from pathlib import Path
from import_stream import plan, specialize
text=Path(sys.argv[1]).read_text(encoding="utf-8")
original=Path(sys.argv[2]).read_text(encoding="utf-8")
actual=plan(text)
if specialize(actual,original)!=original:
    raise ValueError("planner binding disagrees with the native profile")
rows=specialize(actual,original,True)
if rows.count("(%t : !hal.buffer)[%z, %n1024]")!=2 or rows.count("(%y : !hal.buffer)[%z, %n1024]")!=1 or \
   rows.count("kl1-pd1-rows16-q")!=2 or rows.count("execution_barrier")!=1:
    raise ValueError("incomplete rows16 physical binding")
for before,after in [("arith.extsi","arith.extui"),("ro %arg9[","ro %arg4["),
                     ("wo %arg9[","wo %arg4["),("for %c4096]","for %c2048]"),
                     ("await(%5) => %result_0","await(%4) => %result_0"),
                     ("=> %result : !stream.resource<external>","=> %result_0 : !stream.resource<external>"),
                     ("stream.timepoint.await %6 =>","stream.timepoint.await %4 =>"),
                     ("util.return %8 :","util.return %arg0 :"),
                     ("await(%4) => with","await(%result_timepoint) => with"),
                     ("-> tensor<32x64xi8> in","-> tensor<16x128xi8> in"),
                     ("-> tensor<64xi8> in","-> tensor<32xi16> in")]:
    mutation=text.replace(before,after)
    assert mutation!=text
    try: plan(mutation)
    except ValueError: continue
    raise AssertionError(f"accepted modified schedule or precision: {before}")
print("two fused numerical partitions, one 64-byte transient; eleven wrong plans rejected")

