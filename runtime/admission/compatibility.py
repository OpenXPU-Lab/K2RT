"""Classify archived KL1 program identities offline. This module has no device backend."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"tools/kl1"))
from extract_image import image

DISASSEMBLY=re.compile(r"^[ \t]*([0-9a-f]+):[ \t]+((?:[0-9a-f]{2}[ \t]+){4})(\w+)[ \t]*([^\r\n]*)\r?$",re.M)
FAULT="65ed3db541a577aa4369df7f613e8a9771502745f4d80e1da027263284df1360"


def digest(data):
    return sha256(data).hexdigest()


def policy():
    return json.loads((HERE/"isa_profiles.json").read_bytes())


def instructions(code,listing):
    rows=DISASSEMBLY.findall(listing)
    words=b"".join(bytes.fromhex(row[1]) for row in rows)
    if not rows or [int(r[0],16) for r in rows] != list(range(0,len(words),4)):
        raise ValueError("incomplete disassembly addresses")
    ops=[r[2] for r in rows]
    if words!=code:
        if code!=bytes.fromhex("040000f0")+words:
            raise ValueError("disassembly differs from linked code")
        ops.insert(0,"j")
    return ops,rows


def classify(code, *, elf=None, listing=None, profile=None):
    db=policy()
    key=digest(code)
    result=dict(image_sha256=key,bytes=len(code),classification="unanalysable",device_authorized=False)
    # A retired payload also remains retired when padded for transport.
    if key==FAULT or (len(code)>=1752 and digest(code[:1752])==FAULT and not any(code[1752:])):
        return dict(result,classification="historical_fault",reason="retired R3 payload")
    if key in db["blocked_unknown"]:
        return dict(result,classification="unknown_operation_or_behavior",reason=db["blocked_unknown"][key])
    lock=db["images"].get(key)
    if lock is None or elf is None or listing is None:
        return dict(result,reason="missing independent build / raw image bindings")
    if digest(elf)!=lock["elf"] or digest(listing)!=lock["asm"] or image(elf)!=code:
        return dict(result,reason="unmatched ELF or compiler listing")
    try:
        ops,rows=instructions(code,listing.decode("ascii"))
    except (UnicodeError,ValueError) as error:
        return dict(result,reason=str(error))
    foreign=set(ops)-set(db["historical_mnemonics"])
    frames=[int(m[1]) for _,_,op,arg in rows if op=="addi" and (m:=re.fullmatch(r"sp, sp, -(\d+)",arg.strip()))]
    result.update(entry=lock["entry"],new_to_reference=sorted(foreign),opcodes=dict(Counter(ops)),frames=frames,
                  physical_instruction_coverage=None,memory_contract=lock.get("bounds_evidence"))
    if historical_binding_allowed(key,profile):
        return dict(result,classification="historical_device",reason="exact archived image and historical scope")
    if foreign or len(frames)!=1 or frames[0]>16256 or not lock.get("bounds_evidence"):
        return dict(result,classification="unknown_operation_or_behavior",reason="unresolved instruction, memory or frame contract")
    return dict(result,classification="historical_vocabulary_unverified",reason="static vocabulary in a finite reference corpus")


def historical_binding_allowed(key,route):
    """Mandatory local identity check for a subsequent window, before the separate live controller checks."""
    db=policy()
    if key==FAULT or key in db["blocked_unknown"]:
        return False
    item=db["images"].get(key,{})
    expected=item.get("historical_route")
    return expected is not None and json.dumps(route,sort_keys=True)==json.dumps(expected,sort_keys=True)
