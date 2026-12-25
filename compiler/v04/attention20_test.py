# SPDX-License-Identifier: Apache-2.0
"""Exercise calibrated selection with the production ledgers and typed graph API."""

from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from compiler.portfolio import Limits
from compiler.platform.paged_attention import Resident
from frameworks.torch.paged_attention import torch_forward
from compiler.v04 import attention20 as attn
from compiler.v04.commands import Launch, View, Wait


EVIDENCE = Path(__file__).resolve().parents[2] / "docs/research"


def layout(pd, request, scratch=None):
    region = max(request.scratch_bytes(arm) for arm in request.arms) if scratch is None else scratch
    spans = (*request.shape.spans[:-1], region, request.shape.spans[-1])
    views = tuple(View(pd, slot, 256, size) for slot, size in enumerate(spans))
    capacities = {(pd, view.allocation): view.size + 512 for view in views}
    return views, capacities


def limits(request, *, budget=(64 << 20, 64 << 20), caps=attn.CAPS, hardware=attn.HARDWARE):
    return Limits(hardware, caps, frozenset({request.contract}), budget)


class CalibratedAttentionTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.portfolio = attn.Portfolio(EVIDENCE)

    def test_d128_real_holdouts_reuse_calibration_cost_and_select_exact_d(self):
        for geometry, (_, training, held_out) in attn.D128.items():
            for pd in (0, 1):
                proofs = []
                for prefix in (training, held_out):
                    request = attn.Request(attn.ORDERED128, geometry, prefix)
                    args = layout(pd, request)
                    plan = self.portfolio.select(pd, request, *args, limits(request))
                    self.assertEqual(plan.recipes, ("d128.D",))
                    chain, = plan.invoke()
                    self.assertEqual([type(c) for c in chain], [Launch, Launch, Wait])
                    self.assertEqual(tuple(c.owner for c in chain), (pd,) * 3)
                    self.assertEqual(chain[0].arguments[5:-1], geometry)
                    self.assertEqual(chain[0].arguments[4].size, 36864)
                    self.assertEqual(len(plan.offers[0].samples_ns), 24)
                    proofs.append((plan.score_ns, plan.offers[0].proof))
                self.assertEqual(*proofs)

    def test_d32_split_count_is_an_explicit_precision_choice(self):
        for geometry, (_, visible) in attn.D32.items():
            exact = attn.Request(attn.ORDERED32, geometry, visible)
            alternate = attn.Request(attn.SPLIT64_32, geometry, visible)
            for pd in (0, 1):
                args = layout(pd, exact)
                plan = self.portfolio.select(pd, exact, *args, limits(exact))
                self.assertEqual(plan.recipes, ("d32.B",))
                self.assertEqual(plan.invoke()[0][0].arguments[-1], 4)
                with self.assertRaisesRegex(ValueError, "changes arithmetic contract"):
                    self.portfolio.select(pd, exact, *args, limits(exact), arm="D")
                plan = self.portfolio.select(pd, alternate, *args, limits(alternate))
                self.assertEqual(plan.recipes, ("d32.D",))
                self.assertEqual(plan.invoke()[0][0].arguments[-1], 6)
                with self.assertRaisesRegex(ValueError, "no calibrated route"):
                    self.portfolio.select(pd, alternate, *args, limits(exact))

    def test_unsupported_contract_shapes_and_prefixes_fail_closed(self):
        for spec in ((attn.ORDERED128, (28, 16, 2, 2048, 135, 1), (1824,)),
                     (attn.ORDERED128, (1, 1, 1, 2048, 135, 1), (1825,)),
                     (attn.ORDERED32, (8, 1, 1, 8, 2, 1), (8,) * 8),
                     (attn.ORDERED128, (1, True, 1, 2048, 135, 1), (1824,)),
                     ("d128.dot8", (1, 1, 1, 2048, 135, 1), (1824,))):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                attn.Request(*spec)

    def test_capabilities_addresses_and_pool_budget_are_real_gates(self):
        g, (_, p, _) = next(iter(attn.D128.items()))
        request = attn.Request(attn.ORDERED128, g, p)
        views, capacities = layout(0, request)
        for guard in (limits(request, budget=(sum(capacities.values()) - 1, 64 << 20)),
                      limits(request, caps=frozenset()), limits(request, hardware="other")):
            with self.assertRaisesRegex(ValueError, "no calibrated route"):
                self.portfolio.select(0, request, views, capacities, guard)
        for bad in (replace(views[0], owner=1), replace(views[0], offset=257), replace(views[0], size=views[0].size - 4)):
            with self.assertRaises(ValueError):
                self.portfolio.select(0, request, (bad, *views[1:]), capacities, limits(request))
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.portfolio.select(0, request, (*views[:-1], views[0]), capacities, limits(request))

    def test_prepare_preflights_all_image_bytes_before_binding(self):
        geometry, (_, prefix, held_out) = next(iter(attn.D128.items()))
        request = attn.Request(attn.ORDERED128, geometry, prefix)
        plan = self.portfolio.select(0, request, *layout(0, request), limits(request))
        native = Mock()
        with self.assertRaisesRegex(ValueError, "arithmetic or geometry differ"):
            attn.prepare(native, plan, Path("unused"), attn.Request(attn.ORDERED128, geometry, held_out))
        with patch.object(Path, "read_bytes", return_value=b"wrong"), self.assertRaisesRegex(ValueError, "image binding identity"):
            attn.prepare(native, plan, Path("unused"), request)
        self.assertEqual(native.mock_calls, [])

    def test_pytorch_rejects_cross_contract_or_substituted_commands_before_tensor_upload(self):
        geometry, (_, visible) = next(iter(attn.D32.items()))
        exact = attn.Request(attn.ORDERED32, geometry, visible)
        alternate = attn.Request(attn.SPLIT64_32, geometry, visible)
        views, capacities = layout(0, exact)
        native = Mock(extents=capacities)
        exact_commands = attn.lower(0, exact, "B", views, capacities)
        other_commands = attn.lower(0, alternate, "D", views, capacities)
        exact_prepared = attn.Prepared(exact, "B", exact_commands)
        other_prepared = attn.Prepared(alternate, "D", other_commands)
        for resident, graph in ((Resident(native, exact, views, ()), other_prepared),
                                (Resident(native, alternate, views, ()), exact_prepared)):
            with self.assertRaisesRegex(ValueError, "request or contract differs"):
                torch_forward(resident, graph, None, None, None, None)
        wrong = replace(exact_prepared, commands=other_commands)
        with self.assertRaisesRegex(ValueError, "differs from the PyTorch buffer ABI"):
            torch_forward(Resident(native, exact, views, ()), wrong, None, None, None, None)
        self.assertEqual(native.mock_calls, [])

    def test_resident_budget_is_checked_before_native_allocation(self):
        geometry, (_, visible) = next(iter(attn.D32.items()))
        request = attn.Request(attn.ORDERED32, geometry, visible)
        _, guarded = Resident.storage(0, request)
        native = Mock(extents={(0, 7): 128})
        with self.assertRaisesRegex(ValueError, "allocation budget"):
            Resident.allocate(native, 0, request, budget=sum(v.size for v in guarded))
        self.assertEqual(native.mock_calls, [])
