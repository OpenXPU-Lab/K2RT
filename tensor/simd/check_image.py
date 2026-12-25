"""Offline-only lowering check for the FP32 line-padded add. No device calls."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

base=Path(sys.argv[1])
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/kl1"))
from extract_image import image
raw=image((base/"add.elf").read_bytes())
if raw!=(base/"add.bin").read_bytes(): raise ValueError("ELF and extracted image differ")
asm=(base/"add.asm").read_text()
ins=re.findall(r"^\s*[0-9a-f]+: ((?:[0-9a-f]{2} ){4})\s+(\w+)",asm,re.M)
body=b"".join(bytes.fromhex(b) for b,_ in ins)
if raw[4:]!=body: raise ValueError("encoded entry or assembly boundary")
ops=[op for _,op in ins]
expected={"vvadd_s":2,"l_gm2lm":2,"s_lm2gm":1}
if any(ops.count(op)!=count for op,count in expected.items()) or ops[-1]!="ret":
    raise ValueError("vector arithmetic, transfer or return mismatch")
print(json.dumps({"device":False,"logical":len(raw),"extent":(len(raw)+63)//64*64,
                  "sha256":sha256(raw).hexdigest(),"static_instructions":expected}))
