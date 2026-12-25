# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import unittest

from .resident20 import History, Route, choose


class ResidentTests(unittest.TestCase):
    def setUp(self):
        self.inputs = dict(semantics="1"*64, stack="2"*64, contract="ordered", capabilities=frozenset({"cl"}),
                           budget=(128, 128), calls=2)
        self.r = Route("dense", ("3"*64, "4"*64), (100, 80), frozenset({"cl"}), lambda: "dense")
        self.h = History("1"*64, "2"*64, "ordered", (*self.r.commands, "5"*64), (100, 80),
                         ((7, 9, 40), (8, 10, 55), (9, 11, 41)), "6"*64)

    def test_prefix_critical_path_and_budget(self):
        other = replace(self.r, name="local", commands=("7"*64, "8"*64), resident=(101, 80), bind=lambda: "local")
        sample = replace(self.h, commands=other.commands, resident=other.resident, ready_ns=((4, 8),), receipt="9"*64)
        for budget, winner in (((128, 128), "local"), ((100, 80), "dense")):
            opts = dict(self.inputs, budget=budget)
            plan = choose((self.r, other), (self.h, sample), **opts)
            self.assertEqual(plan.invoke(), (winner,))

    def test_approved_whole_request_requires_current_history(self):
        from compiler.portfolio import Limits, digest
        from compiler.registry import Catalog, Provider, manifest
        artifact = digest("runtime")
        route = replace(self.r,capabilities=self.r.capabilities|{artifact})
        opts = dict(self.inputs,capabilities=route.capabilities)
        limits = Limits(opts["stack"],opts["capabilities"],frozenset([opts["contract"]]),opts["budget"])
        offer, = choose([route],[self.h],**opts).offers
        defaults = (Provider(None,offer,None,route.name,artifact,"model"),)
        catalog = Catalog(defaults,limits,"fixture",digest(manifest(defaults,limits,"fixture")))
        result = choose([route],[self.h],catalog=catalog,**opts)
        self.assertEqual(result.invoke(),("dense",))
        for history in ([],[replace(self.h,receipt=digest("other"))],
                        [replace(self.h,ready_ns=((1,2,3),))]):
            with self.assertRaises(ValueError):
                choose([route],history,catalog=catalog,**opts)

    def test_no_contract_stack_or_command_substitution(self):
        for edit in (dict(contract="relaxed"), dict(stack="7"*64), dict(semantics="8"*64),
                     dict(commands=self.r.commands[::-1]), dict(resident=(100, 81)),
                     dict(ready_ns=((7, 7, 8),)), dict(ready_ns=((2, 7),))):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                choose((self.r,), [replace(self.h, **edit)], **self.inputs)
        with self.assertRaises(ValueError):
            choose((self.r,), [self.h, self.h], **self.inputs)
