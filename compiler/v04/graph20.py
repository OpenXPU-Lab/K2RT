# SPDX-License-Identifier: Apache-2.0
"""W8 graph projection paths and their reviewed resident images."""

from dataclasses import dataclass
from hashlib import sha256

from tensor.kl1_hpc_dense import scaleadd


MODES = ("control", "m28", "m1", "both", "auto")
PD_CAPACITY = 64512 * 131072
COMPACT_PINS = {
    "pack": "98fe4557faa3609d7cdb60789fe0e4de25720c557f8a3bc49878cf56c07d3981",
    "product": "7185657a3375796964d60357ea308fb8b3fc6a916024aca68e8970ea0434bb88",
    "finish": "68b5501f0b4293bda10a52d1b55b66e57d7b35631794776e18cf73173b87313d",
}


def compact_stages():
    from tensor.kl1_hpc_dense_compact import chain, contract

    return (("pack", chain.PACK, "cl"), ("product", chain.PRODUCT, "sdnn"), ("finish", contract.FINISH, "cl"))


@dataclass(frozen=True)
class Graph20:
    mode: str
    policy: object
    fast_pack: bool = False
    policy21: object | None = None

    def __post_init__(self):
        if self.mode not in MODES or type(self.fast_pack) is not bool:
            raise ValueError("unknown W20 projection mode")
        if self.policy21 is not None and not (self.mode == "auto" and self.fast_pack):
            raise ValueError("W21 requires W20 auto and exact single-row encoding")

    @property
    def m28(self):
        return self.mode in ("m28", "both", "auto")

    @property
    def m1(self):
        return self.mode in ("m1", "both", "auto")

    def use_m28(self, pd, remaining, n, k, pitch):
        if not self.m28 or remaining < 28 or (28, n, k//32, pitch) not in scaleadd.SHAPES:
            return False
        return self.policy.choose_m28(pd, remaining, n, k, pitch)

    def use_m1(self, pd, n, k, *, output_head=False):
        if not self.m1:
            return False
        from . import group20

        return (group20.supports(n, k, output_head=output_head)
                and self.policy.choose_m1(pd, n, k, output_head=output_head))

    def use_compact(self, pd, n, k, pitch):
        return self.policy21 is not None and self.policy21.choose_compact(pd, n, k, pitch)

    def use_split(self, pd, n, k, *, output_head=False):
        if self.policy21 is None:
            return False
        from . import encode21

        return (encode21.supports(k // 32)
                and self.policy21.choose_split(pd, n, k, output_head=output_head))

    def modules(self, selected):
        if "m28" in selected:
            yield "m28", scaleadd
        if "m1" in selected:
            from . import group20

            yield "m1", group20
        if "encode" in selected:
            from . import encode20

            yield "encode", encode20
        if "split" in selected:
            from . import encode21

            yield "split", encode21

    def catalog(self, directory, selected):
        images = {symbol: image for name, module in self.modules(selected)
                  for symbol, image in module.catalog(directory / name).items()}
        if "compact" in selected:
            for label, kernel, _ in compact_stages():
                payload = (directory / "compact" / (label + ".bin")).read_bytes()
                pin = COMPACT_PINS[label]
                if sha256(payload).hexdigest() != pin:
                    raise ValueError(f"unreviewed compact M28 {label} image")
                images[kernel.symbol] = dict(pc=0, sha256=pin, payload_bytes=len(payload)), payload
        return images

    def engines(self, selected):
        result = {symbol: engine for _, module in self.modules(selected)
                  for symbol, engine in module.engines().items()}
        if "compact" in selected:
            result.update({kernel.symbol: engine for _, kernel, engine in compact_stages()})
        return result

    def report(self):
        result = dict(mode=self.mode, policy=self.policy.report())
        if self.fast_pack:
            result["fast_pack"] = True
        if self.policy21 is not None:
            result["graph21"] = self.policy21.report()
        return result
