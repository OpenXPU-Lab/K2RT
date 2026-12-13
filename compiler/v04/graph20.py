# SPDX-License-Identifier: Apache-2.0
"""W8 graph projection paths and their reviewed resident images."""

from dataclasses import dataclass

from tensor.kl1_hpc_dense import scaleadd


MODES = ("control", "m28", "m1", "both", "auto")
PD_CAPACITY = 64512 * 131072


@dataclass(frozen=True)
class Graph20:
    mode: str
    policy: object
    fast_pack: bool = False

    def __post_init__(self):
        if self.mode not in MODES or type(self.fast_pack) is not bool:
            raise ValueError("unknown W20 projection mode")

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

    def modules(self, selected):
        if "m28" in selected:
            yield "m28", scaleadd
        if "m1" in selected:
            from . import group20

            yield "m1", group20
        if "encode" in selected:
            from . import encode20

            yield "encode", encode20

    def catalog(self, directory, selected):
        return {symbol: image for name, module in self.modules(selected)
                for symbol, image in module.catalog(directory / name).items()}

    def engines(self, selected):
        return {symbol: engine for _, module in self.modules(selected)
                for symbol, engine in module.engines().items()}

    def report(self):
        result = dict(mode=self.mode, policy=self.policy.report())
        if self.fast_pack:
            result["fast_pack"] = True
        return result
