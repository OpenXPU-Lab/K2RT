"""Decode frozen sample data with LLVM MC. Only aggregate instruction counts leave this tool."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import subprocess

FAULT = "65ed3db541a577aa4369df7f613e8a9771502745f4d80e1da027263284df1360"
CAPTURE = "db3bb44e265aba3e19fee3b7f117241d1370556b869368210d52cc7e73bede19"
LINE = re.compile(r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2}\s+){4})(\w+)",re.M)


def digest(data):
    return sha256(data).hexdigest()


def decode(data, command):
    if not data or len(data)%4:
        raise ValueError("expected aligned instruction data")
    words = [" ".join(f"0x{x:02x}" for x in data[p:p+4]) for p in range(0,len(data),4)]
    done = subprocess.run([*command,"-disassemble","-triple=xpu-baidu-none-gnu","-mcpu=xpu"],
                          input="\n".join(words)+"\n",capture_output=True,text=True)
    if done.returncode:
        raise RuntimeError("offline decoder unavailable: " + done.stderr[:240])
    mnemonics = [line.strip().split()[0] for line in done.stdout.splitlines()
                 if line.strip() and not line.strip().startswith((".","#"))]
    return {"sha256":digest(data),"total_words":len(words),"decoded":len(mnemonics),
            "diagnostics":done.stderr.count("warning:")+done.stderr.count("error:"),
            "instruction_counts":dict(sorted(Counter(mnemonics).items()))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("historical_profiles",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    raw=a.capture.read_bytes()
    if digest(raw)!=CAPTURE:
        raise ValueError("R3 source capture identity")
    record, = (r for r in json.loads(raw)["embedded"] if r["sha256"]==FAULT)
    retired=bytes.fromhex(record["bytes_hex"])
    if digest(retired)!=FAULT or len(retired)!=1752:
        raise ValueError("retired sample identity")
    refs={}
    for name,expected in (("q1","d1c276182a73dab8836caf8e874a06bfaa8f2fa46e33c875591158e4f19d803a"),
                          ("q2","5e5c947e36ee181febecdc16031a83a9342e9910cd5d011d1aac1b5fecec129e")):
        code=(a.historical_profiles/(name+".bin")).read_bytes()
        if digest(code)!=expected:
            raise ValueError("calibration image")
        rows=LINE.findall((a.historical_profiles/(name+".asm")).read_text())
        if b"".join(bytes.fromhex(word) for word,_ in rows)!=code[4:]:
            raise ValueError("calibration objdump bytes")
        decoded=decode(code,a.command)
        expected_ops=Counter(op for _,op in rows)+Counter({"j":1})
        if decoded["instruction_counts"]!=dict(expected_ops) or decoded["diagnostics"]:
            raise ValueError("MC and objdump disagree on historical calibration")
        refs[name]=decoded
    fault=decode(retired,a.command)
    seen=set().union(*(r["instruction_counts"] for r in refs.values()))
    res=dict(provider="offline llvm-mc xpu target",physical_submissions=0,
             calibration=refs,retired=fault,additional_mnemonics=sorted(set(fault["instruction_counts"])-seen),
             hardware_fault_pc=None,loaded_device_bytes=None,status="HOLD")
    a.out.write_text(json.dumps(res,indent=2)+"\n")


if __name__=="__main__":
    main()
