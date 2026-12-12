"""Emit typed LLVM integers on local memory. One word carries four signed bytes."""
from pathlib import Path
import re
import sys

def arithmetic(stage):
    if stage not in (1, 2):
        raise ValueError("stage")
    lines = ["""define internal void @qproject(i32* %x, i32* %w, i32* %y) alwaysinline nounwind {
entry:
  br label %row
row:
  %r = phi i32 [0, %entry], [%rn, %tail]
  %base = shl i32 %r, 4
  br label %dot
dot:
  %k = phi i32 [0, %row], [%kn, %dot]
  %a0 = phi i32 [0, %row], [%a4, %dot]
  %j = add i32 %base, %k
  %px = getelementptr i32, i32* %x, i32 %k
  %pw = getelementptr i32, i32* %w, i32 %j
  %vx = load i32, i32* %px, align 4
  %vw = load i32, i32* %pw, align 4"""]
    for lane in range(4):
        for value in ("x", "w"):
            lines.append(f"""  %{value}l{lane} = shl i32 %v{value}, {24-8*lane}
  %{value}{lane} = ashr i32 %{value}l{lane}, 24""")
        lines.append(f"""  %p{lane} = mul i32 %x{lane}, %w{lane}
  %a{lane+1} = add i32 %a{lane}, %p{lane}""")
    lines.append("""  %kn = add i32 %k, 1
  %done = icmp eq i32 %kn, 16
  br i1 %done, label %emit, label %dot
emit:""")
    if stage == 1:
        # The shift is an unsigned byte. Its range was checked before upload.
        lines.append("""  %group = lshr i32 %r, 2
  %lane = and i32 %r, 3
  %bit = shl i32 %lane, 3
  %si = add i32 %group, 1024
  %sp = getelementptr i32, i32* %w, i32 %si
  %word = load i32, i32* %sp, align 4
  %right = lshr i32 %word, %bit
  %shift = and i32 %right, 31
  %full = shl i32 1, %shift
  %half = lshr i32 %full, 1
  %neg = icmp slt i32 %a4, 0
  %inv = sub i32 0, %a4
  %mag = select i1 %neg, i32 %inv, i32 %a4
  %rounded = add i32 %mag, %half
  %absq = lshr i32 %rounded, %shift
  %minusq = sub i32 0, %absq
  %q = select i1 %neg, i32 %minusq, i32 %absq
  %under = icmp slt i32 %q, -128
  %lo = select i1 %under, i32 -128, i32 %q
  %over = icmp sgt i32 %lo, 127
  %sat = select i1 %over, i32 127, i32 %lo
  %byte = and i32 %sat, 255
  %field = shl i32 %byte, %bit
  %py = getelementptr i32, i32* %y, i32 %group
  %first = icmp eq i32 %lane, 0
  br i1 %first, label %tail, label %continued
continued:
  %prior = load i32, i32* %py, align 4
  br label %tail
tail:
  %partial = phi i32 [0, %emit], [%prior, %continued]
  %packed = or i32 %partial, %field
  store i32 %packed, i32* %py, align 4""")
    else:
        lines.append("""  %py = getelementptr i32, i32* %y, i32 %r
  store i32 %a4, i32* %py, align 4
  br label %tail
tail:""")
    lines.append("""  %rn = add i32 %r, 1
  %last = icmp eq i32 %rn, ROWS
  br i1 %last, label %exit, label %row
exit:
  ret void
}""".replace("ROWS", str(64 if stage == 1 else 32)))
    return "\n".join(lines)

def lower(stage, transport):
    entry = rf"^define dso_local xpu_kernel void @k2rt_q{stage}\(" + r", ".join([r"i32 addrspace\(1\)\* %\d+"] * 3) + r"\)"
    if 'target triple = "xpu-baidu-none-gnu"' not in transport or not re.search(entry, transport, re.M):
        raise ValueError("unexpected transport ABI")
    sizes = [int(n) for n in re.findall(r"call void @llvm.xpu.gm2lm\([^\n]+i32 0, i32 (\d+)\)", transport)]
    if sizes != [64, 4160 if stage == 1 else 2048]:
        raise ValueError(f"unexpected input DMA {sizes}")
    stores = re.findall(r'call void asm sideeffect "s_lm2gm [^\n]+?\(i32 (\d+),', transport)
    if stores != [str(64 if stage == 1 else 128)]:
        raise ValueError(f"unexpected output DMA {stores}")
    pattern = r"(?m)^declare (?:(?:dso_local|hidden) )?void @qproject\(i32\*, i32\*, i32\*\)[^\n]*$"
    target, count = re.subn(pattern, lambda _: arithmetic(stage), transport)
    if count != 1:
        raise ValueError("unexpected arithmetic ABI")
    target = re.sub(r'(?m)^!llvm.ident = .*\n', '', target)
    return re.sub(r'(?m)^!\d+ = !\{!"Baidu XPU C/C\+\+ Compiler .*\n', '', target)

if __name__ == "__main__":
    n = int(sys.argv[1])
    source = Path(sys.argv[2]).read_text(encoding="ascii")
    out = Path(sys.argv[3])
    (out / f"q{n}.ll").write_text(arithmetic(n) + "\n", encoding="ascii")
    (out / f"q{n}.target.ll").write_text(lower(n, source), encoding="ascii")
