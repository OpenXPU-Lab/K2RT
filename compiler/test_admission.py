# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from unittest import TestCase

from .admission import RegionCatalog, RegionProvider
from .portfolio import Limits, Op, Registry, View, digest


class AdmissionTests(TestCase):
    def setUp(self):
        self.op = Op("map", (13,), "f32", digest("sequential"))
        self.view = View("flat", "domain5")
        self.data = dict(images={"map": digest("binary")}, entries=[
            dict(samples={"pair": [36, 42, 39]}, report_sha256=digest("observations"))])
        self.provider = RegionProvider("pair", "map", "f32", "flat", "ordered", 2,
                                       tuple(self.data["images"].items()),
                                       lambda shape, width: self.assertEqual((shape, width), ((13,), 2)),
                                       lambda: "lower-two")

    def catalog(self, *providers):
        return RegionCatalog(self.data, digest(self.data), "ordered", providers or (self.provider,),
                             lambda e: (self.op, self.view, 4), "target-a")

    def test_pinned_selections_and_lifetime(self):
        catalog = self.catalog()
        self.data["entries"][0]["samples"]["pair"][0] = 400
        reg = Registry()
        catalog.bind(reg, self.op, self.view, "target-a", (8,))
        limits = Limits("target-a", frozenset(), frozenset(["ordered"]), (8,))
        plan = reg.choose((self.op,) * 4, self.view, self.view, limits)
        self.assertEqual(plan.score_ns, 40)
        self.assertEqual(plan.invoke(), ("lower-two", "lower-two"))
        with self.assertRaises(ValueError):
            reg.choose((self.op,) * 4, self.view, self.view, replace(limits, budget=(7,)))

    def test_no_relabel(self):
        catalog = self.catalog()
        for op, view, hw in [(self.op, self.view, "target-b"),
                             (self.op, replace(self.view, placement="domain2"), "target-a"),
                             (self.op, replace(self.view, layout="blocked"), "target-a"),
                             (replace(self.op, semantic_sha256=digest("relaxed")), self.view, "target-a")]:
            with self.assertRaises(ValueError):
                catalog.bind(Registry(), op, view, hw, (8,))

    def test_image_contract_and_region_guards(self):
        for bad in [replace(self.provider, artifacts=(("map", digest("other binary")),)),
                    replace(self.provider, contract="relaxed")]:
            with self.assertRaises(ValueError):
                self.catalog(bad)
        with self.assertRaises(ValueError):
            self.catalog(self.provider, self.provider)
        for bad in [replace(self.provider, width=3), replace(self.provider, dtype="f16")]:
            with self.assertRaises(ValueError):
                self.catalog(bad).bind(Registry(), self.op, self.view, "target-a", (8,))
        self.data["entries"][0]["samples"]["unknown"] = [20]
        registry = Registry()
        with self.assertRaises(ValueError):
            self.catalog().bind(registry, self.op, self.view, "target-a", (8,))
        self.assertFalse(registry._items)

    def test_mixed_family_collision_cannot_leave_partial_registration(self):
        registry = Registry()
        self.catalog().bind(registry, self.op, self.view, "target-a", (8,))
        before = dict(registry._items)
        (offer, lower), = before.values()
        with self.assertRaisesRegex(ValueError, "duplicate calibration"):
            registry.register_many([(replace(offer, recipe="new"), lower), (offer, lower)])
        self.assertEqual(registry._items, before)
