# SPDX-License-Identifier: Apache-2.0
"""Offline checks. Test times and hardware identities are synthetic."""
from dataclasses import replace
import unittest
from unittest.mock import PropertyMock, patch

from compiler.platform.mixed35 import Node, Tensor
from compiler.portfolio import Limits, View, digest
from runtime.endpoints36 import Allocation, EndpointLease, Space
from runtime.q4_mlp35 import Q4MLPSession

from .capacity import Budget, Pool, Span
from .cost36 import Component, Price, REQUEST_TERMS, Trial
from .formats import Weight
from .mlp35 import CONTRACT, H, HOST, I, MLP, N32, Provider, _PACKED, resident_graph, select


PROOF = digest("fixture evidence")
SCOPE = digest("fixture graph scope")
IMAGES = digest("fixture image family")


class Cost36(unittest.TestCase):
    def setUp(self):
        self.weights = tuple(Weight(role, "Q4_0", n, k, digest(role))
                             for role, n, k in (("g", I, H), ("u", I, H), ("d", H, I)))
        self.mlp = MLP(self.weights, allowed_contracts=frozenset((CONTRACT, CONTRACT + ".community-h")))
        self.budget = Budget((Pool(0, 1 << 30, 32768), Pool(1, 1 << 30, 32768)),
                             (Span("prefix", 0, "hbm", 1024, 0, 1),))
        self.limits = Limits("K200 fixture", frozenset(("kl1.cl", "kl1.sdnn", "mlp35.sd17", "pd0")),
                             frozenset((digest(self.mlp.op),)), self.budget.limits, requests=3)

    def describe(self, mlp=None, *, budget=None, limits=None, **changes):
        values = dict(gate_encoder="act37", domains=(0,), placement=(HOST.view, HOST.view),
                      implementation=IMAGES, reserved=(1 << 27, 1024, 0, 0))
        return (mlp or self.mlp).describe(limits or self.limits, budget or self.budget, **(values | changes))

    def price(self, key, scope=SCOPE):
        components = (
            Component(frozenset(("sdnn", "weight_read", "scale_read")), 4, 91, PROOF, 64),
            Component(frozenset(("cross_domain",)), 21, 82, PROOF, 4096),
            Component(frozenset(("wait",)), 8, 99, PROOF),
        )
        return Price(key, scope, PROOF,
                     (Trial("a", 100, PROOF, components), Trial("b", 107, PROOF)),
                     (Trial("cold", 40, PROOF, (Component(frozenset(("preprocess",)), 0, 18, PROOF),
                                               Component(frozenset(("upload",)), 18, 39, PROOF))),),
                     (0, 0, 0, 0))

    def test_rows_are_distinct_and_only_m1_has_a_native_entry(self):
        keys = []
        for rows in (1, 4, 8, 16, 32):
            model = replace(self.mlp, m=rows)
            key = self.describe(model)
            self.assertEqual(model.op.shape, key.shape)
            self.assertEqual(key.shape, (rows, I, H))
            self.assertEqual((key.weight_format, key.group_size), ("Q4_0", 32))
            keys.append(key.sha256)
            if rows != 1:
                with self.assertRaisesRegex(ValueError, "execution is available for M=1"):
                    model.prepare(None, None, None, None, None, gate_encoder="act37",
                                  owner_path=None, owner_sha256=None, xre_path=None, xre_sha256=None)
                with self.assertRaisesRegex(ValueError, "operation contract"):
                    select(model, (), replace(self.limits, contracts=frozenset((digest(model.op),))),
                           self.budget, resident_key=PROOF, lookup_price=lambda *_: None)
        self.assertEqual(len(set(keys)), 5)
        for rows in (True, 0, 2, 64):
            with self.assertRaises(ValueError):
                replace(self.mlp, m=rows)
        old_fields = dict(weights=self.weights, precision=self.mlp.precision,
                          allowed_contracts=self.mlp.allowed_contracts)
        self.assertEqual(self.mlp.op.semantic_sha256, digest((CONTRACT, N32, old_fields)))

    def test_every_price_key_dimension_is_exact(self):
        key = self.describe()
        price = self.price(key)
        alternate = (
            self.describe(replace(self.mlp, m=8)),
            replace(key, shape=(1, I-32, H)),
            replace(key, shape=(1, I, H+32)),
            self.describe(replace(self.mlp, weights=(replace(self.weights[0], sha256=PROOF), *self.weights[1:]))),
            replace(key, panel=replace(N32, name="fixture.other.panel")),
            replace(key, precision=replace(key.precision, accumulator="other-order")),
            replace(key, precision=replace(key.precision, activation="other-activation")),
            self.describe(activation_grouping="whole-batch-full-k"),
            replace(key, activation_peak_range=(0x02fe0002, 0x7f7ffffe, True)),
            self.describe(gate_encoder="community"),
            self.describe(engines=("kl1.cl",)),
            self.describe(domains=(1,)),
            self.describe(placement=(HOST.view, View("f32.row", "pd0"))),
            self.describe(limits=replace(self.limits, hardware="other device")),
            self.describe(implementation=PROOF),
            replace(key, budget=(1 << 29, *key.budget[1:])),
            replace(key, budget=(key.budget[0], 32767, *key.budget[2:])),
            self.describe(reserved=(key.reserved[0], 0, 0, 0)),
            self.describe(budget=replace(self.budget, state=())),
        )
        for mismatch in alternate:
            with self.subTest(key=mismatch.sha256), self.assertRaisesRegex(ValueError, "measurement key"):
                price.to_cost(mismatch, SCOPE)
        with self.assertRaisesRegex(ValueError, "graph scope"):
            price.to_cost(key, PROOF)
        with self.assertRaises(ValueError):
            replace(key, group_size=16)
        with self.assertRaises(ValueError):
            replace(key, weight_format="Q4_K")
        with self.assertRaises(ValueError):
            replace(key, reserved=(key.budget[0] + 1, *key.reserved[1:]))

    def test_price_counts_wall_time_once_and_validates_attribution(self):
        key = self.describe()
        price = self.price(key)
        self.assertGreater(sum(c.elapsed for c in price.requests[0].components), price.requests[0].wall_ns)
        normalized = price.to_cost(key, SCOPE, require_setup=True)
        self.assertEqual(tuple(t.elapsed for t in normalized.trials), (100, 107))
        self.assertEqual(normalized.setup_ns, 40)
        self.assertEqual(normalized.receipt, PROOF)
        self.assertEqual(replace(price, setup=()).to_cost(key, SCOPE, require_setup=False).setup_ns, 0)
        with self.assertRaisesRegex(ValueError, "setup"):
            replace(price, setup=()).to_cost(key, SCOPE, require_setup=True)
        with self.assertRaisesRegex(ValueError, "setup"):
            price.to_cost(key, SCOPE, require_setup=False)
        all_terms = Component(REQUEST_TERMS, 0, 1, PROOF)
        self.assertEqual(replace(price, requests=(Trial("opaque", 1, PROOF, (all_terms,)),))
                         .to_cost(key, SCOPE).trials[0].elapsed, 1)
        with self.assertRaisesRegex(ValueError, "wrong phase"):
            replace(price, requests=price.setup)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replace(price, requests=(price.requests[0],) * 2)
        with self.assertRaises(ValueError):
            replace(price.requests[0], wall_ns=90)
        with self.assertRaises(ValueError):
            Component(frozenset(("preprocess", "sdnn")), 0, 1, PROOF)

    def test_portfolio_lookup_matches_exact_key_and_charges_setup_once(self):
        session = object.__new__(Q4MLPSession)
        session._pd = 0
        session._gate_encoder = "act37"
        session._stack_digests = {"native": PROOF, "owner": PROOF, "xre": PROOF}
        session._weight_digests = {"gw": PROOF}
        session._owner_label = "fixture owner"
        session._state = "new"
        session.resident_bytes = 1 << 27
        provider = Provider(self.mlp, session, digest((self.mlp._identity, session.weights_sha256)), _PACKED)

        def quote(key, scope):
            self.assertEqual(key.implementation, provider.implementation)
            self.assertEqual(key.reserved, (session.resident_bytes + 1024, 0, 0, 0))
            return self.price(key, scope)

        with patch.object(Q4MLPSession, "program_sha256", new_callable=PropertyMock, return_value=IMAGES):
            program = select(self.mlp, (provider,), self.limits, self.budget,
                             resident_key=PROOF, lookup_price=quote)
            self.assertEqual(program.plan.score_ns, 40 + 3 * 107)
            self.assertEqual(program.steps[0].cost.price.requests[0].components[0].transferred_bytes, 64)
            self.assertIs(program.steps[0].binding, session)
            with self.assertRaisesRegex(ValueError, "measurement key"):
                select(self.mlp, (provider,), self.limits, self.budget, resident_key=PROOF,
                       lookup_price=lambda key, scope: self.price(replace(key, shape=(8, I, H)), scope))
            with self.assertRaisesRegex(ValueError, "no calibrated"):
                select(self.mlp, (provider,), self.limits, self.budget, resident_key=PROOF,
                       lookup_price=lambda *_: None)

            # The resident graph accounts for the Q4 owner and a separate
            # typed endpoint owner in the same HBM pool.
            lease = EndpointLease()
            allocation = Allocation(Space.HBM, 0, 0, "separate owner", 1, 1, 1, 1024)
            lease.register(allocation, attest=lambda _: True)
            args = ((Node("mlp", self.mlp.op, ("x",), Tensor("y", (1, H), "f32")),),
                    (Tensor("x", (1, H), "f32"),), ("y",))
            graph = resident_graph(*args, self.limits, self.budget, (provider,), resident_key=PROOF,
                                   endpoint_lease=lease)
            self.assertEqual(graph.reserved[0], session.resident_bytes + allocation.capacity + 1024)
            # An unrelated KV reservation cannot be borrowed by another live endpoint.
            lease.register(replace(allocation, handle=2), attest=lambda _: True)
            with self.assertRaisesRegex(ValueError, "inventory"):
                graph._check_reservation()
        self.assertTrue(session.unopened)
