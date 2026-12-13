# SPDX-License-Identifier: Apache-2.0
"""Compile projection runs over one resident W8 view with measured row providers."""
from compiler.admission import RegionCatalog, RegionProvider
from compiler.portfolio import Limits, Op, Registry, View, check, digest


PROFILES = {
    "paired": "14eeb5a223f15909d98a77808dbb44ee15815431cf9fddbeda657fac5b81da73",
    "three": "76527f86c7aa227ee0e38113296c5669156df1e4ce6637d94793ff70f2b18225",
}
ROWS = {"single": 1, "pairs": 2, "quad": 4, "three": 2}


class RowPolicy:
    """Price a row region from balanced four-row windows, not isolated launches.

    Graph allocation is checked separately. All alternatives share the same
    preallocated weight and scratch view. No extra pool credit is assumed.
    """
    def __init__(self, profile):
        self.variant = profile["variant"]
        self.pin = digest(profile)
        check(PROFILES.get(self.variant) == self.pin, "unknown row calibration or image set")
        self._plans = {}
        from . import multi17, stream16
        if self.variant == "three":
            from . import multi17_three
            variants = (("three", "three", multi17_three),)
        else:
            variants = (("single", "row", stream16), ("pairs", "multi", multi17),
                        ("quad", "multi", multi17))
        contract = "stream16." + self.variant
        providers = []
        for arm, prefix, module in variants:
            artifacts = tuple((prefix + "_" + k, v) for k, v in module.IMAGE_PINS.items())

            def validate(shape, width, engine=module):
                rows, n, k = shape
                check(rows == 1 and k % 32 == 0, "projection region")
                args = (n, k // 32, 16, 0) if width == 1 else (width, n, k // 32, n)
                _, weights, scales, _, output = engine.product_spans(args)
                check((weights, scales, output) == (n*k, n*k//16, width*n*4),
                      "incompatible W8 weight or output extent")

            providers.append(RegionProvider(arm, "project.row", "W8", "w8.planes.k32", contract,
                                            ROWS[arm], artifacts, validate, lambda size=ROWS[arm]: size))

        def decode(entry):
            m, k, n, pitch = entry["shape"]
            check(m == 4 and pitch == n, "row calibration key")
            op = Op("project.row", (1, n, k), "W8", digest([contract, n, k]))
            return op, View("w8.planes.k32", f"pd{entry['pd']}"), m

        self.catalog = RegionCatalog(profile, self.pin, contract, providers, decode, "kl1." + self.pin)

    def __call__(self, pd, remaining, n, k, pitch=None):
        check(pitch is None or type(pitch) is int and pitch == n, "unmeasured projection pitch")
        key = (pd, remaining, n, k)
        check(all(type(i) is int for i in key) and remaining > 0, "projection extent")
        check(self.variant != "three" or remaining % 2 == 0, "three-digit tail")
        if key not in self._plans:
            reg = Registry()
            contract = "stream16." + self.variant
            op = Op("project.row", (1, n, k), "W8", digest([contract, n, k]))
            view = View("w8.planes.k32", f"pd{pd}")
            hw = "kl1." + self.pin
            limits = Limits(hw, frozenset(), frozenset([contract]), (0,))
            self.catalog.bind(reg, op, view, hw, (0,))
            plan = reg.choose((op,) * remaining, view, view, limits)
            self._plans[key] = (plan.invoke()[0], plan.record())
        return self._plans[key][0]

    def report(self):
        return dict(variant=self.variant, profile_sha256=self.pin,
                    regions=[dict(pd=p, remaining=m, n=n, k=k, tile=tile, **record)
                             for (p, m, n, k), (tile, record) in sorted(self._plans.items())])


# Fingerprint of the graph consumer, distinct from the component benchmark.
GRAPH_NATIVE = "ba24b0217dcc8d7c808194e68cfdb19761a1818417936ed1f62b9a2c44f1c09c"
XRE = "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0"


def check_target(grants, native_pin, sysroot):
    """Restrict replay of this calibration to the measured KL1 stack."""
    check(native_pin == GRAPH_NATIVE, "unmeasured projection library")
    check(grants and len({g["pci"] for g in grants}) == 1 and
          all(g["pd"] == g["ordinal"] and g["model"] == 0 for g in grants), "projection grants")
    address = grants[0]["pci"]
    bdf = f"{address >> 16:04x}:{address >> 8 & 255:02x}:{address >> 3 & 31:02x}.{address & 7}"
    card = sysroot / "bus/pci/devices" / bdf
    check((card / "vendor").read_text().strip() == "0x1d22"
          and (card / "device").read_text().strip() == "0x3684"
          and (card / "driver").resolve(strict=True).name == "kunlun"
          and (sysroot / "module/kunlun/srcversion").read_text().strip() == "8CF75387174F7A3E77321BC",
          "unmeasured projection hardware or driver")
