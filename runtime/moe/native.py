"""Host orchestration for native signed INT8 experts and a bound pool FC provider."""
from dataclasses import dataclass
from hashlib import sha256
import math
if __package__:
    from .dispatch import I8, POOL, f32, require
else:
    from dispatch import I8, POOL, f32, require


def quantize(rows, m, width):
    packed, scales = bytearray(m * width), []
    for i, row in enumerate(rows):
        require(len(row) == width, "invalid activation width")
        row = tuple(map(f32, row))
        peak = max(map(abs, row))
        scale = f32(peak / 127) if peak else 1.
        require(scale > 0, "activation scale underflow")
        scales.append(scale)
        for j, x in enumerate(row):
            packed[i * width + j] = max(-127, min(127, round(f32(x / scale)))) & 255
    return bytes(packed), scales


def swiglu(gate, up):
    # Stable sigmoid for large negative inputs.
    out = []
    for g, u in zip(gate, up):
        t = math.exp(-abs(g))
        out.append(f32(u * g * ((t if g < 0 else 1.) / (1. + t))))
    return out


@dataclass(frozen=True)
class NativeWorker:
    """submit(owner, key, stage, (M,N,K), W, X) returns (owner, flat FP32 dots).

    The trusted provider owns the generation, leases and stream. It must wait for
    completion, check guards and use four 127.f maxima for both signed inputs.
    Input and output rows are host material, never device addresses.
    """
    owner: tuple
    inputs: list
    materials: dict
    submit: object

    def __call__(self, batch):
        e = batch.expert
        require(batch.backend == POOL and batch.owner == self.owner and e.formats == I8,
                "wrong owner or native format")
        parts = self.materials.get(e.id, ())
        require(len(parts) == 3, "missing projections")
        weights, scales = zip(*parts)
        require(all(type(w) is bytes and len(w) == e.hidden * e.intermediate and 128 not in w
                    for w in weights) and sha256(b"".join(weights)).hexdigest() == e.digest,
                "invalid native matrix or material identity")
        scales = tuple(map(f32, scales))
        require(min(scales) > 0, "invalid weight scale")
        output = []
        for stage, shape, items in batch.projections():
            m, n, k = shape
            index = ("gate", "up", "down").index(stage)
            if stage == "gate":
                require(all(0 <= i.token < len(self.inputs) for i in items), "activation index")
                x, xscale = quantize([self.inputs[i.token] for i in items], m, k)
            elif stage == "down":
                x, xscale = quantize([swiglu(g, u) for g, u in zip(gate, up)], m, k)
            owner, dots = self.submit(self.owner, e.key, stage, shape, weights[index], x)
            require(owner == self.owner and len(dots) == m*n, "wrong FC owner or extent")
            require(all(f32(d) == int(d) and abs(d) <= 127**2 * k for d in dots),
                    "invalid signed dot product")
            require(not any(dots[len(items)*n:]), "nonzero padded output")
            rows = [[f32(d * xscale[i] * scales[index]) for d in dots[i*n:(i+1)*n]]
                    for i in range(len(items))]
            if stage == "gate":
                gate = rows
            elif stage == "up":
                up = rows
            else:
                output.extend(rows)
        return output
