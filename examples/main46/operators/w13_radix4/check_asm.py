# SPDX-License-Identifier: Apache-2.0
"""Audit linked W13 gain and output sites in both builds."""
import json
from pathlib import Path
import re
import sys

def check(path, shape):
    t=path.read_text()
    c={int(pc,16): op for pc,op in re.findall(r"(?m)^\s*([0-9a-f]+):[^\n]+\t(\S[^\n]+)$",t)}
    assert "<unknown>" not in t and "fix2float_u." not in t
    assert [c[i] for i in (8,12,16)] == ["addi sp, zero, 16256","addi sp, sp, -384","addi r30, sp, 384"]
    assert c[0x35c]=="addi r2, r30, -64"
    spill=132 if shape=="qkvz" else 136
    assert c[0x360]==f"sw_lm r2, -{spill}(r30)" and c[0x3f4]==f"lw_lm r2, -{spill}(r30)"
    assert c[0x3f0]=="addi r1, zero, 64" and c[0x3fc]=="mfence"
    assert c[0x3f8]==("l_gm2lm r1, r2, 0(r5)" if shape=="qkvz" else "l_gm2lm r1, r2, 0(r4)")
    assert len([v for v in c.values() if v.startswith("l_gm2lm")])==1
    rs=[pc for pc,v in c.items() if v=="rs_row r2, r1, r1, 16"]
    assert rs==([0x1484,0x148c] if shape=="qkvz" else [0x149c,0x14a4])
    assert c[rs[0]+4]=="ori r1, r1, 64" and c[rs[0]-12]=="rs_cfg zero, r4, r20, 1"
    assert c[0x28]=="addi r20, zero, 2" and c[rs[0]-8]=="rs_cfg zero, r4, zero, 3"
    final=0xc58 if shape=="qkvz" else 0xc64
    assert c[final-4]=="addi r3, zero, 128" and c[final-8]=="slli r1, r1, 13"
    assert c[final]=="l2_mov r2, r1, r3, 0"
    return {"entry_frame_bytes":384,"gain_lm":[16192,16256],"gain_dma_pc":"0x3f8",
            "rs_row_pcs":[hex(pc) for pc in rs],"output_dma_pc":hex(final),"output_bytes":128}

def main(root):
    result={}
    for shape in ("qkvz","out"):
        a,b=(check(root/side/f"{shape}.asm",shape) for side in ("a","b"))
        assert a==b
        result[shape]=a
    print(json.dumps({"status":"pass","builds":result},indent=2))

if __name__=="__main__":
    main(Path(sys.argv[1]))
