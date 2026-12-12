"""Identify the two ownership libraries shared by the normally linked consumers on Linux."""
import ctypes
import json
import os
from pathlib import Path
import torch

root = Path(__file__).resolve().parent
libraries = ("libk2rt.so", "libk2rt_card.so", "libk2rt_reduce.so", "libk2rt_stage.so",
             "libk2rt-kl1.so", "libk2rt-ort-card.so", "k2rt_torch.so")
handles = {name: ctypes.CDLL(str(root / name), mode=os.RTLD_NOW | os.RTLD_LOCAL) for name in libraries}
files = {}
for line in Path("/proc/self/maps").read_text().splitlines():
    fields = line.split(None, 5)
    if len(fields) == 6 and Path(fields[5]).name in libraries:
        files.setdefault(Path(fields[5]).name, set()).add((fields[5], fields[3], int(fields[4])))
for name in libraries:
    expected = root / name
    bindings = files.get(name, set())
    if len(bindings) != 1 or next(iter(bindings))[0] != str(expected) or next(iter(bindings))[2] != expected.stat().st_ino:
        raise ValueError(f"ambiguous or unexpected binding for {name}: {bindings}")

def symbols(name):
    return {lib: ctypes.cast(getattr(handle, name), ctypes.c_void_p).value
            for lib, handle in handles.items() if hasattr(handle, name)}

core = symbols("k2rt_buffer_get_api")
card = symbols("k2rt_card_get_api")
if not {"libk2rt.so","libk2rt_card.so","k2rt_torch.so","libk2rt-ort-card.so"} <= core.keys() or len(set(core.values())) != 1:
    raise ValueError(f"runtime function resolved inconsistently: {core}")
if not {"libk2rt_card.so","k2rt_torch.so","libk2rt-ort-card.so"} <= card.keys() or len(set(card.values())) != 1:
    raise ValueError(f"card function resolved inconsistently: {card}")
print(json.dumps(dict(torch=torch.__version__, mapped={n: list(next(iter(v))) for n,v in files.items()},
                      runtime=core,card=card),indent=2))
