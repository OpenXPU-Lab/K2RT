"""Record the frozen xpu1 GM-to-LM split contract used by the candidate."""

import hashlib
import json
from pathlib import Path
import re
import sys


path = Path(sys.argv[1])
raw = path.read_bytes()
text = raw.decode("utf-8")
guard = "#if defined(__arch_xpu1__) || defined(__xpu_on_host__)"


def function(name):
    pattern = rf"(?m)^static [^\n]*\b{name}\([^\n]*\) \{{([^{{}}]*)^\}}"
    body = re.search(pattern, text)
    if body is None or body.start() < text.index(guard):
        raise ValueError(f"missing {name} under the xpu1 header")
    return body[1], text.count("\n", 0, body.start()) + 1


expect = {
    "cfg_haddr": ["__builtin_xpu_cfghaddr"],
    "mfence": ["__builtin_xpu_mfence"],
    "GM2LM_ASYNC": ["__builtin_xpu_gm2lm", "lowptr(srcptr)"],
    "GM2LM": ["cfg_haddr(highptr(srcptr))", "__builtin_xpu_gm2lm", "lowptr(srcptr)", "mfence()"],
}
lines = {}
for name, statements in expect.items():
    body, line = function(name)
    offsets = [body.find(statement) for statement in statements]
    if min(offsets) < 0 or offsets != sorted(offsets):
        raise ValueError(f"unexpected {name} body")
    if name == "GM2LM_ASYNC" and ("cfg_haddr" in body or "mfence" in body):
        raise ValueError("async wrapper unexpectedly configures or fences")
    lines[name] = line

print(json.dumps({
    "header": "xpu/kernel/cluster_memory.h",
    "sha256": hashlib.sha256(raw).hexdigest(),
    "xpu1_function_lines": lines,
    "synchronous_helper_configures_high_address_and_fences": True,
    "split_helper_requires_explicit_high_address_and_fence": True,
    "physical_overlap_verified": None,
}, indent=2))
