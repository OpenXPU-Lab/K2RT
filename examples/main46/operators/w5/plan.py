# SPDX-License-Identifier: Apache-2.0
"""One GDN layer per invocation. Only the owner chooses a PD and allocates storage."""
from compiler.v04.commands import View, Wait
from pair import Pair
import compose


class Plan:
    def __init__(self, projection, middle):
        self.projection = projection
        self.middle = middle
        self.offsets = {}
        self.bytes = dict(weights=0, state=0, scratch=0)
        self.sizes = compose.sizes(projection, middle)
        for name, size in self.sizes.items():
            if name in projection.WEIGHTS or name in ("taps", "norm", "dt_a"):
                kind = "weights"
            elif name in ("state", "next_state", "history", "next_history"):
                kind = "state"
            else:
                kind = "scratch"
            start = self.bytes[kind]
            self.offsets[name] = (kind, start)
            self.bytes[kind] = (start + size + 255) & ~255

    def views(self, arenas, parity):
        """Use three owner-supplied arena views, each at least its requested size."""
        if type(parity) is not int or parity not in (0, 1):
            raise ValueError("state parity")
        result = {}
        for name, (kind, offset) in self.offsets.items():
            base = arenas[kind]
            if not isinstance(base, View) or base.size < self.bytes[kind]:
                raise ValueError("arena " + kind)
            result[name] = View(base.owner, base.allocation, base.offset + offset, self.sizes[name])
        if parity:
            for src, dst in (("history", "next_history"), ("state", "next_state")):
                result[src], result[dst] = result[dst], result[src]
        return result

    def commands(self, views, caps, pd):
        """Return one ordered launch sequence and its sole tail wait."""
        return (*compose.step(self.projection, self.middle, views, caps, pd), Wait(pd))

    def status_roles(self):
        """Owner verifies each 64-byte status row before publishing state or Y."""
        return ("status", *self.projection.status)


def layer(entry, middle):
    """Select from a trusted tensor inventory with GGML shape order [K,N]."""
    for key, shape in (("input", [2048, 12288]), ("output", [4096, 2048]),
                       ("control", [2048, 64]), ("taps", [4, 8192]), ("dt", [32]),
                       ("decay", [32]), ("rms", [128])):
        t = entry[key]
        if t["shape"] != shape or any(type(i) is not int for i in t["shape"]):
            raise ValueError("GDN shape " + key)
        if key == "control" and t["format"] != "BF16":
            raise ValueError("control type")
        if key not in ("control", "input", "output") and t["format"] != "F32":
            raise ValueError("GDN middle type " + key)
        count = 1
        for size in shape:
            count *= size
        stride = {"Q4_K":144, "Q5_K":176, "Q6_K":210, "IQ4_XS":136,
                  "BF16":512, "F32":1024}.get(t["format"])
        if not stride or type(t["bytes"]) is not int or t["bytes"]*256 != count*stride:
            raise ValueError("GDN extent " + key)
    return Plan(Pair(entry["input"]["format"], entry["output"]["format"]), middle)
