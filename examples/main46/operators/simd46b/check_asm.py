# SPDX-License-Identifier: Apache-2.0
"""Prove the manifested DMA layout against the pinned compiled CL assembly."""
from collections import Counter
from pathlib import Path
import json
import re
import sys


def proof(path):
    text = Path(path).read_text()
    by_pc = {int(pc, 16): ins for pc, ins in re.findall(
        r"(?m)^\s*([a-f0-9]+):[^\n]+\t([^\n]+)$", text)}
    assert "<unknown>" not in text and "fix2float_u." not in text
    assert by_pc[8] == "addi sp, zero, 16256"
    assert by_pc[12] == "addi sp, sp, -13504"
    assert by_pc[16] == "addi r30, sp, 13504"
    moves = [
        ("aux", 0xf98, "r1", 12992, 0xfa0, "l_gm2lm r25, r1, 0(r23)", (320,576)),
        ("header", 0x105c, "r28", 12416, 0x10e8, "l_gm2lm r5, r28, 0(r1)", (4096,8192)),
        ("partial", 0x1060, "r19", 4096, 0x1208, "l_gm2lm r5, r19, 0(r1)", (4096,4096)),
        ("y", 0x166c, "r1", 4224, 0x17bc, "s_lm2gm r5, r1, 0(r6)", (128,128)),
    ]
    ranges = []
    for name, at, reg, delta, pc, instruction, lengths in moves:
        assert by_pc[at] == f"addi {reg}, r30, -{delta}"
        assert by_pc[pc] == instruction
        base = 16256-delta
        assert base % 64 == 0 and all(n % 64 == 0 for n in lengths)
        assert 16256-13504 <= base < base + max(lengths) <= 16256
        ranges.append({"name": name, "pc": hex(pc), "lm": base,
                       "lengths": lengths, "max_end": base + max(lengths)})
    assert set(pc for pc, ins in by_pc.items() if "gm2lm" in ins or "lm2gm" in ins) == {m[4] for m in moves}
    assert all(a["max_end"] <= b["lm"] for a,b in zip(sorted(ranges,key=lambda r:r["lm"]),
                                                     sorted(ranges,key=lambda r:r["lm"])[1:]))
    opcodes = Counter(ins.split()[0] for ins in by_pc.values())
    kinds = ("vvadd_s", "vvsub_s", "vvmul_s", "svmul_s")
    assert all(opcodes[name] for name in kinds)
    assert not any("fma" in name or "madd" in name or name == "jal" for name in opcodes)
    scratch_deltas = range(13312, 13055, -32)
    assert all(re.search(rf"addi r\d+, r30, -{delta}$", text, re.M) for delta in scratch_deltas)
    scratch = [16256-delta for delta in scratch_deltas]
    assert all(addr % 32 == 0 and 16256-13504 <= addr < addr+32 <= ranges[0]["lm"] for addr in scratch)
    return {"frame":13504,"instructions":{name:opcodes[name] for name in kinds},
            "dma":ranges,"scratch8":scratch}


if __name__ == "__main__":
    a,b = map(proof,sys.argv[1:])
    assert a == b
    print(json.dumps({"status":"pass",**a},indent=2))
