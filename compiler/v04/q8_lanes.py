"""Binary-preserving, output-vector Q8_0 panels. One physical panel per constant."""
from dataclasses import replace

from . import q8_simd_v2 as base
from .commands import Signature, View, overlaps

LAYOUT = "group32-tile128-block4-col32-row32-q8_0"
SCHEMA = "k2rt-kl1-q8-projection-perf-review/v1"
RAW, FEATURES, eligible = base.RAW, base.FEATURES, base.eligible

def _bf_spans(args, decode):
    w, x, y = base.variant_spans(args, decode)
    expanded = w//34*66
    if expanded > 1 << 32:
        raise ValueError("BF-code weight span exceeds one aperture")
    return expanded,x,y


class Projection:
    """A reviewed implementation and its storage contract travel together."""
    SCHEMA, RAW, FEATURES = SCHEMA, RAW, FEATURES
    eligible = staticmethod(eligible)

    def __init__(self, name):
        group, prefix = {"lane": (32, "k2rt_perf_q8_"),
                         "bfcode": (32, "k2rt_perf_q8_bfcode_"),
                         "bf_il": (32, "k2rt_perf_q8_bf_il_"),
                         "narrow_il": (16, "k2rt_perf_q8_narrow_il_"),
                         "narrow": (16, "k2rt_perf_q8_narrow_"),
                         "interleave": (32, "k2rt_perf_q8_interleaved_")}[name]
        self.group = group
        self.LAYOUT = f"group{group}-tile128-block4-col32-row{group}-q8_0"
        self.bfcode = name in ("bfcode", "bf_il")
        if self.bfcode:
            self.LAYOUT = "group32-tile128-block4-col32-row32-bfcode-q8_0"
        self.PANEL = Signature(RAW.operation, RAW.types, (self.LAYOUT, *RAW.layout[1:]))
        self.KERNELS = tuple(replace(k, symbol=prefix+mode, signature=Signature(
            "project_"+name+"_"+mode, self.PANEL.types, self.PANEL.layout))
            for k,mode in zip(base.KERNELS, ("decode","prefill"), strict=True))

        if self.bfcode:
            self.KERNELS = tuple(replace(kernel,pointer_spans=lambda args,d=i==0:_bf_spans(args,d))
                                 for i,kernel in enumerate(self.KERNELS))

    def specialize_projection(self, op, max_terms):
        if op.signature != self.PANEL:
            raise ValueError("lane-packed weight signature required")
        # Narrow panels still use whole pairs so wire byte offsets stay 64B-aligned.
        if self.bfcode:
            w,x,y,n,k,t = op.arguments
            size = base.spans(n,k,t,n)[0]//34*66
            if not isinstance(w,View) or w.size != size or size>1<<32 or overlaps(w,y):
                raise ValueError("BF-code weight span or alias")
            op = replace(op,arguments=(replace(w,size=size//66*34),x,y,n,k,t))
        tiles = base.specialize_projection(replace(op, signature=base.PANEL), max_terms)
        if self.bfcode:
            expanded = []
            for tile in tiles:
                v,*rest = tile.arguments
                v = replace(v,offset=w.offset+(v.offset-w.offset)//34*66,size=v.size//34*66)
                expanded.append(replace(tile,arguments=(v,*rest)))
            tiles = expanded
        return tuple(replace(tile, signature=self.KERNELS[tile.arguments[-2] != 1].signature) for tile in tiles)

    def encode(self, data):
        import numpy as np
        base.validate_panel_scales(data)
        g = self.group
        old = np.frombuffer(data, dtype="u1").reshape(-1, 32, 4, 34)
        if g == 32:
            if self.bfcode:
                # Exactly represent signed integer codes, keeping the original scale bits.
                blocks = old.transpose(0,2,1,3)
                out = np.empty((len(old),4,32*66),dtype="u1")
                out[:,:,:64].reshape(-1,4,32,2)[:] = blocks[:,:,:,:2]
                q = blocks[:,:,:,2:].view("i1").transpose(0,1,3,2)
                codes = (q.astype("<f4").view("<u4")>>16).astype("<u2")
                out[:,:,64:].view("<u2").reshape(-1,4,32,32)[:] = codes
                return out.tobytes()
            return _transpose(old,g)
        raise ValueError("group16 requires the full K stride")

    def pack(self, data, shape):
        if self.group == 32:
            return self.encode(data)
        import numpy as np
        base.validate_panel_scales(data)
        # The split is outside K tiles: each 16-row group owns its full K span.
        k = shape.inputs//128
        old = np.frombuffer(data, dtype="u1").reshape(-1,k,2,16,4,34)
        blocks = old.transpose(0,2,1,3,4,5).reshape(-1,16,4,34)
        return _transpose(blocks,16)


def _transpose(old, g):
    import numpy as np
    blocks = old.transpose(0,2,1,3)
    out = np.empty((len(blocks),4,g*34),dtype="u1")
    out[:,:,:2*g].reshape(-1,4,g,2)[:] = blocks[:,:,:,:2]
    out[:,:,2*g:].reshape(-1,4,32,g)[:] = blocks[:,:,:,2:].swapaxes(2,3)
    return out.tobytes()


def encode(data):
    return Projection("lane").encode(data)
