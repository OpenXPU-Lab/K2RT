# SPDX-License-Identifier: Apache-2.0
"""Measured KL1 choices over the W20 M28 and exact M1 execution contracts."""

from argparse import ArgumentParser
import json
from pathlib import Path

from compiler.portfolio import Limits, Offer, Op, Registry, View, check, digest
from tensor.kl1_hpc_dense import scaleadd
from tensor.kl1_hpc_dense_compact import chain
from tensor.kl1_hpc_simd import lowering as simd

from . import encode20
from .row_policy17 import GRAPH_NATIVE, XRE, check_target as _check_target


PIN = "63df244929b8464c56ad5f5cce70176ceb0b0fbfc83e3296c7755c91251c4288"
MODES = ("compact", "split", "both", "auto")
PRICE_FILE = Path(__file__).with_name("prices21.json")
CAPACITY = 64512 * 131072
HARDWARE = "kl1.k200.3684.stock-8cf7538.xre-9eb81f8"
CONTRACTS = {"compact": "stream16.three.scaleadd.ordered", "split": "stream16.m1.two-digit.rne"}
CAPABILITIES = {"compact": scaleadd.PRODUCT.capabilities | simd.CAPS, "split": simd.CAPS}
ARMS = {"compact": ("scaleadd.m28", "compact.m28"), "split": ("exact.m1", "simd.split.m1")}


def check_target(grants, native_pin, sysroot):
    """Qualify the stock graph host before using W21's component comparisons."""
    check(grants and all(type(g["pd"]) is int and g["pd"] in (0, 1) for g in grants)
          and len({g["pd"] for g in grants}) == len(grants), "W21 physical domain grants")
    _check_target(grants, native_pin, sysroot)


def extents(family, shape):
    if family == "compact":
        return sum(scaleadd.spans(shape)), sum(chain.spans(shape))
    groups = shape[1]
    _, _, _, pack_shift = simd.shape_params(shape)
    original = sum(encode20.pack_spans((1, groups, pack_shift)))
    return original, original + simd.scratch_bytes(shape)


def build_prices(directory):
    """Rebuild the staged price file from the two approved public ledgers."""
    from tools.hpc import compact, m1split

    original = json.loads((directory / "hpc-compact-ledger.json").read_bytes())
    split = json.loads((directory / "hpc-m1-split.json").read_bytes())
    compact_stats = {row["id"]: row for row in compact.replay(original)}
    verified = m1split.verify(split)["stats"]
    compact_images = {**compact.IMAGES, **compact.PACKS}
    check(all(compact_images[kernel.symbol] == pin for kernel, _, pin in scaleadd.STAGES.values())
          and split["images"] == {"exact": encode20.IMAGE_PIN, "peak": simd.IMAGE_PINS["peak"], "simd": simd.IMAGE_PINS["simd"]},
          "W21 executable catalogs differ from price evidence")

    regions = {}

    def add(family, shape, row, receipt, samples):
        check(all(len(values) == 24 for values in samples), "W21 confirmation sample count")
        key = family, row["pd"], tuple(shape)
        state = regions.setdefault(key, [])
        state.append(dict(id=row["id"], case_sha256=digest(row), receipt_sha256=receipt, samples_ns=samples))

    for row in original["cases"]:
        if row["stage"] != "confirm":
            continue
        stats = compact_stats[row["id"]]
        check(row["path"] == "fp32" and row["native_sha256"] == m1split.PROVIDER and row["commands"] == [3, 3]
              and stats["confirmed"], "W21 compact resident confirmation")
        samples = [[trial[3] for trial in row["trials"] if trial[0] > 0 and trial[1] == arm] for arm in "AB"]
        add("compact", row["shape"], row, original["windows"][row["window"]]["receipt_sha256"], samples)
    confirmed, = (window for window in split["windows"] if window["phase"] == "confirmation")
    for row in confirmed["cases"]:
        shape = row["shape"][:2]
        check(tuple(row["shape"]) == simd.shape_params(tuple(shape)) and set(verified[row["id"]]["paired_medians"]) == {"AB", "BA"},
              "W21 split encoder confirmation")
        samples = [[trial["elapsed_ns"] for trial in row["trials"] if trial["pair"] >= 0 and trial["arm"] == arm]
                   for arm in ("exact", "split")]
        add("split", shape, row, confirmed["receipt_sha256"], samples)
    expected = {("compact", pd, shape) for pd in (0, 1) for shape in scaleadd.SHAPES}
    expected |= {("split", pd, (1, groups)) for pd in (0, 1) for groups in (64, 192)}
    check(regions.keys() == expected and sum(map(len, regions.values())) == 14, "W21 calibrated shape/domain inventory")
    return dict(schema="k2rt.graph21.prices.v1", hardware=HARDWARE, component_provider_sha256=m1split.PROVIDER,
                graph_provider_sha256=GRAPH_NATIVE, xre_sha256=XRE,
                sources={"hpc-compact-ledger.json": digest(original), "hpc-m1-split.json": digest(split)},
                images={"compact": compact_images, "split": split["images"]},
                regions=[dict(family=family, pd=pd, shape=list(shape), live_bytes=list(extents(family, shape)),
                              evidence=regions[family, pd, shape]) for family, pd, shape in sorted(regions)])


def load_prices(source=PRICE_FILE):
    prices = json.loads(Path(source).read_bytes())
    check(digest(prices) == PIN, "changed W21 region calibration")
    return prices


class Policy21:
    """Rank same-contract alternatives, then check the actual complete arenas."""

    def __init__(self, mode, budget, *, prices=PRICE_FILE, hardware=HARDWARE, capabilities=None):
        check(mode in MODES and isinstance(budget, (tuple, list)) and len(budget) == 2
              and all(type(x) is int and 0 < x <= CAPACITY for x in budget), "W21 projection limits")
        check(hardware == HARDWARE, "unmeasured W21 hardware")
        self.mode, self.budget, self.hardware = mode, tuple(budget), hardware
        self.capabilities = CAPABILITIES["compact"] if capabilities is None else capabilities
        check(type(self.capabilities) is frozenset and self.capabilities <= CAPABILITIES["compact"], "W21 graph capabilities")
        self.calibration = load_prices(prices)
        self._prices = {(row["family"], row["pd"], tuple(row["shape"])): row for row in self.calibration["regions"]}
        self._decisions = {}
        self._allocated = None

    def _choose(self, family, pd, shape, available_bytes):
        check(type(pd) is int and pd in (0, 1), "W21 physical domain")
        check(available_bytes is None or type(available_bytes) is int and available_bytes >= 0, "W21 region byte budget")
        index = family, pd, shape
        if self.mode not in (family, "both", "auto") or index not in self._prices:
            return False
        available = min(self.budget[pd], available_bytes) if available_bytes is not None else self.budget[pd]
        key = (*index, available)
        if key not in self._decisions:
            price = self._prices[index]
            needs = extents(family, shape)
            check(tuple(price["live_bytes"]) == needs, "W21 region ABI byte extents differ from evidence")
            contract = CONTRACTS[family]
            op = Op("project.m28" if family == "compact" else "activation.encode.m1", shape,
                    "W8" if family == "compact" else "f32", digest([contract, shape]))
            view = View("w8.planes.k32" if family == "compact" else "stream16.activation.k1024", f"pd{pd}")
            limit = tuple(available if i == pd else cap for i, cap in enumerate(self.budget))
            limits = Limits(self.hardware, self.capabilities, frozenset({contract}), limit)
            registry = Registry()
            arms = (0, 1) if self.mode == "auto" else (1,)
            for arm in arms:
                samples = tuple(time for row in price["evidence"] for time in row["samples_ns"][arm])
                offer = Offer(ARMS[family][arm], (op,), view, view, self.hardware, CAPABILITIES[family], contract,
                              tuple(needs[arm] if i == pd else 0 for i in range(2)), samples,
                              digest([PIN, price, arm]))
                registry.register(offer, lambda enabled=bool(arm): enabled)
            chosen = registry.choose((op,), view, view, limits)
            use, = chosen.invoke()
            record = dict(family=family, pd=pd, shape=list(shape), contract=contract, live_bytes=list(needs),
                          region_budget_bytes=available, evidence=[row["id"] for row in price["evidence"]], **chosen.record())
            self._decisions[key] = use, record
        return self._decisions[key][0]

    def choose_compact(self, pd, n, k, pitch, *, available_bytes=None):
        check(all(type(i) is int and i > 0 for i in (n, k, pitch)), "W21 compact projection dimensions")
        return k % 32 == 0 and self._choose("compact", pd, (28, n, k // 32, pitch), available_bytes)

    def choose_split(self, pd, n, k, *, output_head=False, available_bytes=None):
        check(type(output_head) is bool and all(type(i) is int and i > 0 for i in (n, k)), "W21 single-row projection dimensions")
        # N and output-head routing are properties of the unchanged consumer.
        return k % 32 == 0 and self._choose("split", pd, (1, k // 32), available_bytes)

    def fit(self, allocations):
        check(len(allocations) == 2 and all(type(x) is int and 0 <= x <= cap for x, cap in zip(allocations, self.budget, strict=True)),
              "whole graph exceeds W21 projection budget")
        self._allocated = tuple(allocations)
        return True

    def report(self):
        return dict(mode=self.mode, budget=list(self.budget), allocated=self._allocated, hardware=self.hardware,
                    prices_sha256=PIN, sources=dict(self.calibration["sources"]),
                    regions=[row for _, (_, row) in sorted(self._decisions.items())])


def main():
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--write", type=Path)
    cli.add_argument("--evidence", type=Path, required=True)
    args = cli.parse_args()
    report = build_prices(args.evidence)
    if args.verify:
        check(report == load_prices(), "W21 staged calibration cannot be reproduced")
    else:
        args.write.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(digest(report))


if __name__ == "__main__":
    main()
