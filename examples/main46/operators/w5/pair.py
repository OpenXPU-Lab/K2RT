# SPDX-License-Identifier: Apache-2.0
"""Adapter for independently selected QKVZ and Out storage contracts."""
import dense46
import w5
import iq_views


def _sections(module, front):
    if module is iq_views:
        return module.ARGS[:5] if front else module.ARGS[5:]
    if module is w5:
        return w5.ARGS[:4] if front else w5.ARGS[4:]
    return tuple(module.ARGS[r] for r in (module.FRONT if front else module.BACK))


class Pair:
    """Pass to compose.step. Storage names are scoped to one layer."""

    def __init__(self, qkvz, out):
        if qkvz not in ("Q4_K", "Q5_K", "IQ4_XS") or out not in ("Q4_K", "Q5_K", "Q6_K", "IQ4_XS"):
            raise ValueError("no GDN projection pair for these GGUF types")
        a = {"Q4_K": dense46, "Q5_K": w5, "IQ4_XS": iq_views}[qkvz]
        b = {"Q4_K": w5, "Q5_K": w5, "Q6_K": dense46, "IQ4_XS": iq_views}[out]
        self.formats = (qkvz, out)
        self.status = tuple("code_status"+str(i) for i, kind in enumerate(self.formats) if kind == "IQ4_XS")
        self.front, self.back = a.front, b.back
        self.ROLES = a.FRONT + b.BACK
        self.IMAGES = tuple(dict.fromkeys(self.ROLES))
        self.ARGS = _sections(a, True) + _sections(b, False)
        self.SIZES = {}
        self.SYMBOLS = {}
        weights = []
        for provider, front in ((a, True), (b, False)):
            for role in (provider.FRONT if front else provider.BACK):
                self.SYMBOLS[role] = provider.SYMBOLS[role]
            for keys in _sections(provider, front):
                for key in keys:
                    if type(key) is int:
                        continue
                    if key in self.SIZES:
                        if self.SIZES[key] != provider.SIZES[key]:
                            raise ValueError("incompatible view " + key)
                        continue
                    self.SIZES[key] = provider.SIZES[key]
                    if key in provider.WEIGHTS:
                        weights.append(key)
        self.WEIGHTS = tuple(weights)
