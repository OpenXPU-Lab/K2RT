# SPDX-License-Identifier: Apache-2.0
"""Fictitious costs exercise offline ordering only. There is no device fixture."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from compiler.portfolio import digest
from compiler.lowbit.binding import Binding, Entry, check_bound
from compiler.lowbit.formats import Weight
from compiler.lowbit.capacity import PanelLayout, Shard, Pool, Span, paged_kv
from compiler.lowbit.provider import Layer, Precision, Provider
from compiler.lowbit.planning import Candidate, KReduction, Quote, Workload, select
from compiler.lowbit.scales import ScaleBounds


RULES = Precision("f16", "q8_1", "signed-i8", "i32/f32", "f16", "K32", "rne",
                  scale_subnormals="preserve")
POOLS = (Pool(0, 1 << 20, 4096), Pool(1, 1 << 20, 4096))
CAPS = frozenset({"test.dot", "transport.test-copy", "reduce.left-first"})


def layer(fmt, pd, label):
    w = Weight(label, fmt, 256, 256, digest(label))
    return Layer(w, 1, RULES, (Shard(pd, 0, 256, 0, 256),))


def recipe(work, i, src, dst, name, scratch=()):
    l = work.layers[i]
    p = Provider(name, l.weight.format, l.precision, "test-loader", "test-dot", 8, 1,
                 (("decode", "scale", "dot"),), frozenset({"test.dot"}), digest(name), panel=l.panel)
    pds = {src, dst} | {s.pd for s in l.shards}
    return Candidate(i, p, src, dst, scratch, "local" if len(pds) == 1 else "test-copy",
                     l.precision.reduction)


def entry(work, candidate, ns, setup=0):
    return candidate, Quote(candidate.key(work), (ns,), setup)


def wsd_panel():
    return PanelLayout("wsd-164", "Q4_K", (("weights", 128), ("coefficients", 32), ("source_scales", 4)),
                       scale_limits=(0x53FF, 0x53FF), required_scale_subnormals="preserve")


class OfflinePortfolio(TestCase):
    def setUp(self):
        self.a = layer("Q4_K", 0, "a")
        self.b = layer("IQ3_XXS", 1, "b")
        self.graph = Workload((self.a, self.b), POOLS, "test-board", CAPS, 0, 1)

    def test_global_boundary_beats_local_cheapest_without_implicit_transfer(self):
        g = self.graph
        a = recipe(g, 0, 0, 0, "cheap")
        b = recipe(g, 1, 1, 1, "local-b")
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(g, [entry(g, a, 1), entry(g, b, 1)])
        move = recipe(g, 0, 0, 1, "early-copy")
        late = recipe(g, 1, 0, 1, "late-copy")
        plan = select(g, [entry(g, a, 1), entry(g, move, 4), entry(g, late, 8), entry(g, b, 1)])
        self.assertEqual(plan.regions, (move, b))
        self.assertEqual((plan.mode, plan.score_ns), ("simulation", 5))
        self.assertFalse(hasattr(plan, "invoke"))
        with self.assertRaisesRegex(ValueError, "explicit movement"):
            replace(move, transport="local").footprint(g)
        no_link = replace(g, capabilities=frozenset({"test.dot"}))
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(no_link, [entry(no_link, move, 4), entry(no_link, b, 1)])

    def test_scratch_budget_includes_tied_weight_kv_and_io(self):
        state = paged_kv("cache", 0, tokens=17, page_tokens=16, k_token_bytes=4,
                         v_token_bytes=4, metadata_page_bytes=8, begin=0, end=2, alignment=64)
        # One 36 KiB Q4_K matrix, two 192 B pages and two 512 B I/O buffers.
        fixed = 256 * 144 + 384 + 1024
        g = Workload((self.a, self.a), (Pool(0, fixed, 64),), "test", CAPS, 0, 0, state)
        entries = []
        for i in (0, 1):
            for cost, name, tier, amount in [(3, "fits", "l3", 64),
                                              (2, "hbm", "hbm", 1), (1, "large", "l3", 65)]:
                temp = Span(name, 0, tier, amount, i, i + 1, 64)
                entries.append(entry(g, recipe(g, i, 0, 0, name, (temp,)), cost))
        plan = select(g, entries)
        self.assertEqual(plan.peak_bytes, (fixed, 64))
        self.assertEqual(plan.score_ns, 6)
        self.assertEqual(select(replace(g, pools=(Pool(0, fixed, 128),)), entries).score_ns, 2)
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(replace(g, pools=(Pool(0, fixed-1, 4096),)), entries)

    def test_two_precision_contracts_share_one_resident_panel(self):
        panel = PanelLayout("split-codes", "Q4_K", (("codes", 128), ("scales", 16)))
        p2 = replace(self.a, panel=panel, precision=replace(RULES, activation="k32-p2"))
        p3 = replace(p2, precision=replace(RULES, activation="k32-p3"))
        required = 256 * 144 + 1024
        g = Workload((p2, p3), (Pool(0, required, 0),), "test", CAPS, 0, 0)
        choices = [entry(g, recipe(g, i, 0, 0, name), 1) for i, name in enumerate(("p2", "p3"))]
        self.assertEqual([s.size for s in g.reservations], [256 * 128, 256 * 16])
        self.assertEqual(select(g, choices).peak_bytes, (required, 0))
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(replace(g, pools=(Pool(0, required - 1, 0),)), choices)
        retained = replace(g, layers=(replace(p2, keep_raw=True), p3))
        choices = [entry(retained, recipe(retained, i, 0, 0, name), 1) for i, name in enumerate(("p2", "p3"))]
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(retained, choices)
        with_raw = required + self.a.weight.nbytes
        self.assertEqual(select(replace(retained, pools=(Pool(0, with_raw, 0),)), choices).peak_bytes, (with_raw, 0))

    def test_distinct_panels_and_raw_residency_are_each_charged_once(self):
        first = PanelLayout("split-codes", "Q4_K", (("codes", 128), ("scales", 16)))
        second = PanelLayout("wide-scales", "Q4_K", (("codes", 128), ("scales", 32)))
        panel1 = replace(self.a, panel=first, keep_raw=True)
        panel2 = replace(self.a, panel=second)
        raw = self.a
        values = (panel1, raw, panel2, panel1)
        expected = 256 * (144 + 144 + 160) + 1024
        g = Workload(values, (Pool(0, expected, 0),), "test", CAPS, 0, 0)
        choices = [entry(g, recipe(g, i, 0, 0, f"layout-{i}"), 1) for i in range(len(values))]
        self.assertEqual(len(g.reservations), 5)
        self.assertEqual(select(g, choices).peak_bytes, (expected, 0))
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(replace(g, pools=(Pool(0, expected - 1, 0),)), choices)
        with self.assertRaisesRegex(ValueError, "weight identity"):
            replace(g, layers=(panel1, replace(panel2, weight=replace(raw.weight, offset=64))))
        other_owner = (Shard(1, 0, 256, 0, 256),)
        with self.assertRaisesRegex(ValueError, "weight identity"):
            replace(g, layers=(panel1, replace(panel2, shards=other_owner)), pools=POOLS)

    def test_raw_file_tiles_remain_available_when_panel_is_resident(self):
        panel = PanelLayout("split-codes", "Q4_K", (("codes", 128), ("scales", 16)))
        l = replace(self.a, panel=panel, keep_raw=True)
        g = replace(self.graph, layers=(l,), target_pd=0)
        provider = recipe(g, 0, 0, 0, "panel").provider
        shard = l.shards[0]
        first = next(provider.tiles(l, shard, space="gguf"))
        self.assertEqual(first.spans, tuple(l.weight.tile(first.n0, first.rows, first.k0, first.cols)))
        with self.assertRaisesRegex(ValueError, "raw resident tile addresses"):
            provider.tiles(l, shard, space="resident")
        self.assertEqual(next(replace(provider, panel=None).tiles(l, shard)), first)

    def test_layout_switch_rejects_incompatible_providers_and_prices(self):
        panel = PanelLayout("split-codes", "Q4_K", (("codes", 128), ("scales", 16)))
        renamed = replace(panel, name="another-layout")
        wrong_format = PanelLayout("q4-block", "Q4_0", (("codes", 16), ("scale", 2)))
        l = replace(self.a, panel=panel)
        g = replace(self.graph, layers=(l,), target_pd=0)
        c = recipe(g, 0, 0, 0, "panel")
        q = Quote(c.key(g), (1,))
        for invalid in (None, renamed):
            wrong = replace(c, provider=replace(c.provider, panel=invalid))
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "panel layout mismatch"):
                    wrong.footprint(g)
                with self.assertRaisesRegex(ValueError, "stale"):
                    select(g, [(wrong, q)])
        for changed in (replace(l, panel=renamed), replace(l, keep_raw=True)):
            with self.assertRaisesRegex(ValueError, "stale"):
                select(replace(g, layers=(changed,)), [(c, q)])
        with self.assertRaisesRegex(ValueError, "panel layout"):
            replace(l, panel=wrong_format)
        with self.assertRaisesRegex(ValueError, "panel layout"):
            replace(c.provider, panel=wrong_format)
        with self.assertRaisesRegex(ValueError, "keep_raw"):
            replace(self.a, keep_raw=True)

    def test_bounded_wsd_panel_has_164_bytes_per_weight_block(self):
        # Original d has a sign bit; dmin uses the same unsigned magnitude.
        block = bytes.fromhex("ffd3ff53") + bytes(140)
        raw = block * 256
        weight = replace(self.a.weight, sha256=sha256(raw).hexdigest())
        bounds = ScaleBounds.scan(weight, (raw[:3], raw[3:]))
        self.assertEqual(bounds.maxima, (0x53FF, 0x53FF))
        l = replace(self.a, weight=weight, panel=wsd_panel(), scale_bounds=bounds)
        required = 256 * 164 + 1024
        g = Workload((l,), (Pool(0, required, 0),), "test", CAPS, 0, 0)
        candidate = recipe(g, 0, 0, 0, "bounded-panel")
        quote = entry(g, candidate, 1)
        self.assertEqual([s.size for s in g.reservations], [256 * 128, 256 * 32, 256 * 4])
        self.assertEqual(select(g, [quote]).peak_bytes, (required, 0))
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(replace(g, pools=(Pool(0, required - 1, 0),)), [quote])

    def test_panel_scale_bounds_must_cover_fields_of_the_same_weight(self):
        panel = wsd_panel()
        with self.assertRaisesRegex(ValueError, "panel scale limits"):
            replace(self.a, panel=panel)
        for words in ((0x5400, 0x53FF), (0x53FF, 0x5400)):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, "panel scale limits"):
                replace(self.a, panel=panel, scale_bounds=ScaleBounds(self.a.weight, words))
        other_weight = replace(self.a.weight, sha256=digest("other raw bytes"))
        for bounds in (object(), ScaleBounds(other_weight, (0x53FF, 0x53FF))):
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "exact weight"):
                replace(self.a, panel=panel, scale_bounds=bounds)
        l = replace(self.a, panel=replace(panel, scale_limits=(0x53FF, 0x5000)),
                    scale_bounds=ScaleBounds(self.a.weight, (0x53FF, 0x5000)))
        with self.assertRaisesRegex(ValueError, "panel scale limits"):
            replace(l, scale_bounds=ScaleBounds(self.a.weight, (0x5000, 0x53FF)))

    def test_panel_subnormal_requirement_is_independent_of_magnitude_limits(self):
        l = replace(self.a, panel=wsd_panel(), scale_bounds=ScaleBounds(self.a.weight, (0, 0)))
        flush = replace(RULES, scale_subnormals="flush-signed-zero")
        with self.assertRaisesRegex(ValueError, "matching scale subnormal handling"):
            replace(l, precision=flush)
        g = replace(self.graph, layers=(l,), target_pd=0)
        provider = recipe(g, 0, 0, 0, "bounded-panel").provider
        with self.assertRaisesRegex(ValueError, "matching scale subnormal handling"):
            replace(provider, precision=flush)
        with self.assertRaisesRegex(ValueError, "unknown panel scale subnormal"):
            replace(l.panel, required_scale_subnormals="unchecked")
        self.assertEqual(replace(self.a, precision=flush).precision, flush)
        generic = replace(l.panel, scale_limits=None, required_scale_subnormals=None)
        self.assertIsNone(replace(self.a, panel=generic, precision=flush).scale_bounds)
        self.assertEqual(replace(provider, panel=generic, precision=flush).precision, flush)

    def test_scale_evidence_and_layout_requirements_are_pricing_identity(self):
        panel = wsd_panel()
        l = replace(self.a, panel=panel, scale_bounds=ScaleBounds(self.a.weight, (0x53FF, 0x53FF)))
        g = replace(self.graph, layers=(l,), target_pd=0)
        original = recipe(g, 0, 0, 0, "old-quote")
        old_quote = Quote(original.key(g), (1,))
        changed_layers = (replace(l, scale_bounds=ScaleBounds(self.a.weight, (0x5300, 0x53FF))),
                          replace(l, panel=replace(panel, scale_limits=(0x5400, 0x53FF))),
                          replace(l, panel=replace(panel, required_scale_subnormals=None)))
        for changed in changed_layers:
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "stale"):
                updated = replace(g, layers=(changed,))
                select(updated, [(recipe(updated, 0, 0, 0, "old-quote"), old_quote)])

    def test_single_scale_formats_validate_their_own_limit_count(self):
        panel = PanelLayout("iq3-panel", "IQ3_XXS", (("quant", 96), ("scale", 2)), scale_limits=(0x53FF,))
        valid = replace(self.b, panel=panel, scale_bounds=ScaleBounds(self.b.weight, (0x53FF,)))
        self.assertEqual(valid.scale_bounds.maxima, (0x53FF,))
        for bad in ((0x53FF, 0x53FF), (0x7C00,), [0x53FF]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(panel, scale_limits=bad)

    def test_non_equivalent_precision_image_format_shape_and_weight_are_not_prices(self):
        g = replace(self.graph, layers=(self.a,), target_pd=0)
        a = recipe(g, 0, 0, 0, "p")
        q = Quote(a.key(g), (1,))
        for p in (replace(a.provider, format="IQ3_S"),
                  replace(a.provider, precision=replace(RULES, activation="f16")),
                  replace(a.provider, precision=replace(RULES, scale="K256"))):
            wrong = replace(a, provider=p)
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                select(g, [entry(g, wrong, 1)])
        for changed in (replace(self.a, m=2),
                        replace(self.a, weight=replace(self.a.weight, sha256="b"*64))):
            with self.assertRaisesRegex(ValueError, "stale"):
                select(replace(g, layers=(changed,)), [(a, q)])
        with self.assertRaisesRegex(ValueError, "stale"):
            select(g, [(replace(a, provider=replace(a.provider, image_sha256="c"*64)), q)])
        with self.assertRaisesRegex(ValueError, "weight identity"):
            replace(g, layers=(self.a, changed))

    def test_external_replay_requires_entire_quote_and_no_synthetic_prices(self):
        g = replace(self.graph, layers=(self.a,), target_pd=0)
        a = recipe(g, 0, 0, 0, "p")
        entry_spec = Entry("example_replay", "cl", 0, 4, 16, (1, 1, 1, 2, 2))
        a = replace(a, provider=replace(a.provider, entry=entry_spec, upload_sha256=digest("p-upload")))
        # Test-only pin. A digest does not prove a measurement occurred.
        q = Quote(a.key(g), (9, 2, 3), 4, receipt="a"*64)
        approved = frozenset({digest(q)})
        for changed in (replace(q, setup_ns=0), replace(q, samples_ns=(1,)),
                        replace(q, receipt="b"*64), replace(q, receipt=None)):
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                select(g, [(a, changed)], reviewed=approved)
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            select(g, [(a, q)])
        self.assertEqual(select(g, [(a, q)], reviewed=approved, requests=3).score_ns, 13)
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(g, [])

    def test_replay_binds_raw_image_upload_and_symbol_to_the_quote(self):
        from runtime.native import Native

        g = replace(self.graph, layers=(self.a,), target_pd=0)
        c = recipe(g, 0, 0, 0, "p")
        spec = Entry("synthetic_projection", "cl", 0, 4, 16, (1, 1, 1, 2, 2))
        raw = b"synthetic"
        upload = raw + bytes(-len(raw) % 64)
        raw_sha = sha256(raw).hexdigest()
        upload_sha = sha256(upload).hexdigest()
        p = replace(c.provider, entry=spec, image_sha256=raw_sha, upload_sha256=upload_sha)
        c = replace(c, provider=p)
        quote = Quote(c.key(g), (9, 2, 3), receipt="a" * 64)
        approved = frozenset({digest(quote)})
        for changes in ({"image_sha256": digest("other-raw")}, {"upload_sha256": digest("other-upload")},
                        {"entry": replace(spec, symbol="other_projection")}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "stale"):
                other = replace(c, provider=replace(p, **changes))
                select(g, [(other, quote)], reviewed=approved)

        (binding,) = select(g, [(c, quote)], reviewed=approved).bindings
        self.assertEqual(binding, Binding(0, spec, upload_sha))
        self.assertNotEqual(binding.upload_sha256, p.image_sha256)
        with self.assertRaisesRegex(ValueError, "observed"):
            check_bound(binding, Binding(0, spec, raw_sha))

        # Exercise Native.bind's own hash check with its FFI call replaced.
        native = Native.__new__(Native)
        native.mixed = native.sdnn = False
        native.kernels = {}
        native.session = None
        native.call = Mock()
        kernel = SimpleNamespace(symbol=binding.entry.symbol, cluster_count=binding.entry.clusters,
                                 core_count=binding.entry.cores, kinds=binding.entry.kinds)
        image = {"sha256": binding.upload_sha256, "pc": binding.entry.pc}
        with self.assertRaisesRegex(ValueError, "image payload SHA-256"):
            native.bind(binding.owner, kernel, image, raw, engine=binding.entry.engine)
        native.call.assert_not_called()
        native.bind(binding.owner, kernel, image, upload, engine=binding.entry.engine)
        native.call.assert_called_once()
        self.assertEqual(native.kernels[binding.owner, binding.entry.symbol].digest, upload_sha)

    def test_entry_and_explicit_upload_digest_must_be_supplied_together(self):
        p = recipe(self.graph, 0, 0, 0, "geometry").provider
        spec = Entry("projection", "cl", 0, 4, 16, (1, 1, 1, 2, 2))
        self.assertIsNone(p.entry)
        self.assertIsNone(p.upload_sha256)
        with self.assertRaisesRegex(ValueError, "explicit upload SHA-256"):
            replace(p, entry=spec)
        with self.assertRaisesRegex(ValueError, "explicit upload SHA-256"):
            replace(p, entry=spec, upload_sha256=p.image_sha256.upper())
        with self.assertRaisesRegex(ValueError, "requires an image entry"):
            replace(p, upload_sha256=digest("upload-without-entry"))
        bound = replace(p, entry=spec, upload_sha256=p.image_sha256)
        self.assertEqual(bound.upload_sha256, bound.image_sha256)

    def test_k_split_must_include_ordered_reduction_and_communication(self):
        l = replace(self.a, weight=replace(self.a.weight, k=512),
                    shards=(Shard(0, 0, 256, 0, 256), Shard(1, 0, 256, 256, 256)),
                    precision=replace(RULES, reduction="left-first", partial="f32"))
        g = replace(self.graph, layers=(l,), target_pd=0)
        scratch = (Span("tiles", 1, "l3", 64, 0, 1, 64),)
        c = recipe(g, 0, 0, 0, "split", scratch)
        self.assertEqual(select(g, [entry(g, c, 1)]).peak_bytes,
                         (256*144+1536+2048, 0, 256*144+512+1024, 64))
        for mode in ("none", "unordered"):
            with self.assertRaisesRegex(ValueError, "reduction"):
                replace(c, reduction=mode).footprint(g)
        with self.assertRaisesRegex(ValueError, "scratch"):
            replace(c, scratch=(replace(scratch[0], end=2),))

    def test_reviewed_k_reduction_binds_logical_k_order_target_and_dtype(self):
        ordered = (Shard(1, 0, 256, 0, 256), Shard(0, 0, 256, 256, 256))
        l = replace(self.a, weight=replace(self.a.weight, k=512), shards=ordered[::-1],
                    precision=replace(RULES, reduction="left-first", partial="f32"))
        g = replace(self.graph, layers=(l,), target_pd=0)
        base = recipe(g, 0, 0, 0, "split")
        provider = replace(base.provider, entry=Entry("example_split", "cl", 0, 4, 16, (1, 1)),
                           upload_sha256=digest("split upload"))
        c = replace(base, provider=provider)
        plan = c.placement(g)
        self.assertEqual(plan.shards, ordered)
        self.assertEqual(plan.k_reduction, KReduction("left-first", "f32", 0, (1, 0)))
        for key in (dict(shard_order=(0, 1)), dict(partial="f16"), dict(target_pd=1)):
            with self.assertRaisesRegex(ValueError, "order, target or dtype"):
                replace(c, k_reduction=replace(plan.k_reduction, **key)).footprint(g)

        def reviewed(candidate):
            q = Quote(candidate.key(g), (1,), receipt=digest("test receipt"))
            return select(g, [(candidate, q)], reviewed=frozenset({digest(q)}))

        with self.assertRaisesRegex(ValueError, "explicit ordered reduction"):
            reviewed(c)
        c = replace(c, k_reduction=plan.k_reduction)
        self.assertEqual(reviewed(c).regions, (c,))

    def test_iq_descriptors_allow_geometry_without_native_entry_or_reviewed_price(self):
        g = replace(self.graph, layers=(self.b,), source_pd=1, target_pd=1)
        base = recipe(g, 0, 1, 1, "descriptor")
        c = replace(base, provider=replace(base.provider, image_sha256=None))
        self.assertEqual(select(g, [entry(g, c, 1)]).bindings, ())
        q = Quote(c.key(g), (1,), receipt=digest("test receipt"))
        with self.assertRaisesRegex(ValueError, "descriptor-only format"):
            select(g, [(c, q)], reviewed=frozenset({digest(q)}))
        info = Entry("example_iq", "cl", 0, 4, 16, (1, 1))
        with self.assertRaisesRegex(ValueError, "descriptor-only format"):
            replace(base.provider, entry=info, upload_sha256=digest("iq upload"))

    def test_n_split_assembles_by_logical_row_and_does_not_offer_a_reduction(self):
        ordered = (Shard(1, 0, 128, 0, 256), Shard(0, 128, 128, 0, 256))
        l = replace(self.a, shards=ordered[::-1])
        g = replace(self.graph, layers=(l,), target_pd=0)
        c = recipe(g, 0, 0, 0, "split-n")
        plan = c.placement(g)
        self.assertEqual((plan.split, plan.shards, plan.k_reduction), ("n", ordered, None))
        self.assertEqual([(s.name, s.pd, s.size) for s in plan.working],
                         [("input", 0, 512), ("output", 0, 512), ("input-copy", 1, 512), ("output-shard", 1, 256)])
        with self.assertRaisesRegex(ValueError, "reduction"):
            replace(c, k_reduction=KReduction("left-first", "f32", 0, (1, 0))).placement(g)

    def test_shared_timing_amortization_and_boundary_type(self):
        g = replace(self.graph, layers=(self.a,), target_pd=0)
        cold = recipe(g, 0, 0, 0, "cold")
        hot = recipe(g, 0, 0, 0, "hot")
        quotes = [entry(g, cold, 8), entry(g, hot, 2, 10)]
        self.assertEqual(select(g, quotes).regions, (cold,))
        self.assertEqual(select(g, quotes, requests=2).regions, (hot,))
        with self.assertRaisesRegex(ValueError, "boundary"):
            replace(g, layers=(self.a, replace(self.b, precision=replace(RULES, source="f32"))))

    def test_no_free_remote_input_or_output_even_with_empty_scratch(self):
        left = Shard(0, 0, 128, 0, 256)
        right = Shard(1, 128, 128, 0, 256)
        l = replace(self.a, shards=(left, right))
        needed = 128 * 144 + 512 + 256  # resident shard + X + Y slice
        g = replace(self.graph, layers=(l,), target_pd=0,
                    pools=(POOLS[0], Pool(1, needed, 0)))
        c = recipe(g, 0, 0, 0, "split-n")
        e = entry(g, c, 1)
        self.assertEqual(select(g, [e]).peak_bytes[2], needed)
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(replace(g, pools=(POOLS[0], Pool(1, needed-1, 0))), [e])
        with self.assertRaisesRegex(ValueError, "alignment"):
            replace(g, state=(Span("kv", 1, "hbm", 1, 0, 1),))

    def test_source_stride_and_resident_stride_are_distinct(self):
        w = Weight("table", "IQ3_XXS", 3, 512, "e"*64, 32)
        s0, s1 = (Shard(pd, 0, 3, pd * 256, 256) for pd in (0, 1))
        l = Layer(w, 1, replace(RULES, reduction="left-first", partial="f32"), (s0, s1))
        g = replace(self.graph, layers=(l,))
        p = recipe(g, 0, 0, 1, "split-k").provider
        file_tile, = p.tiles(l, s1)
        packed_tile, = p.tiles(l, s1, space="resident")
        self.assertEqual(file_tile.spans, ((130, 98), (326, 98), (522, 98)))
        self.assertEqual(packed_tile.spans, ((0, 98), (98, 98), (196, 98)))
        self.assertEqual(packed_tile.space, "resident")
        with self.assertRaises(ValueError):
            p.tiles(l, s1, space="shared")
        bad = replace(g, layers=(replace(l, precision=replace(l.precision, partial="none")),))
        with self.assertRaisesRegex(ValueError, "partial"):
            recipe(bad, 0, 0, 1, "split-k").footprint(bad)

    def test_mixed_seven_format_capacity_without_materializing_weights(self):
        # A geometry exercise. No model, real provider, or timing evidence.
        formats = ("Q4_0", "Q4_K", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S")
        shards = (Shard(0, 0, 2048, 0, 4096), Shard(1, 2048, 2048, 0, 4096))
        layers = tuple(Layer(Weight(fmt, fmt, 4096, 4096, digest(fmt)), 8, RULES, shards)
                       for fmt in formats)
        self.assertEqual([l.weight.layout.scale_group_values for l in layers],
                         [32, 32, 32, 32, 32, 16, 16])
        kv = tuple(span for pd in (0, 1) for span in paged_kv(
            "kv", pd, tokens=8193, page_tokens=128, k_token_bytes=512, v_token_bytes=512,
            metadata_page_bytes=16, begin=0, end=len(layers), alignment=64))
        pools = tuple(Pool(pd, 32 << 20, 4096) for pd in (0, 1))
        g = Workload(layers, pools, "test", CAPS, 0, 0, kv)
        entries = [entry(g, recipe(g, i, 0, 0, fmt, tuple(
            Span("tile", pd, "l3", 4096, i, i+1, 64) for pd in (0, 1))), 1)
                   for i, fmt in enumerate(formats)]
        per_pd = (2*9437184 + 6422528 + 7208960 + 4325376 + 4849664 + 5373952)//2
        state = per_pd + 65*(128*1024+64)
        self.assertEqual(select(g, entries).peak_bytes,
                         (state + 131072, 4096, state + 98304, 4096))

    def test_scale_flush_cannot_reuse_a_preserving_price_or_provider(self):
        flush = replace(RULES, scale_subnormals="flush-signed-zero")
        for fmt in ("IQ3_S", "IQ3_XXS", "Q4_K"):
            with self.subTest(fmt=fmt):
                l = layer(fmt, 0, "x")
                g = replace(self.graph, layers=(l,), target_pd=0)
                keep = recipe(g, 0, 0, 0, "provider")
                other = replace(keep, provider=replace(keep.provider, precision=flush))
                self.assertNotEqual(keep.key(g), other.key(g))
                with self.assertRaisesRegex(ValueError, "contract mismatch"):
                    select(g, [entry(g, other, 1)])
                changed = replace(g, layers=(replace(l, precision=flush),))
                with self.assertRaisesRegex(ValueError, "stale"):
                    select(changed, [entry(g, keep, 8)])
                self.assertEqual(select(changed, [entry(changed, other, 8)]).regions, (other,))

    def test_fp32_input_domain_is_independent_of_binary16_weight_scale(self):
        from compiler.lowbit.activation import ActivationRange

        rule = replace(RULES, source="f32", activation="f32", product="f32", accumulator="f32")
        small = ActivationRange(0x2A26FB9C, 0x3F800000, True)
        strict = ActivationRange(0x2B800000, 0x5F800000, True)
        l = replace(self.a, precision=rule, input_range=small)
        g = replace(self.graph, layers=(l,), target_pd=0)
        unknown = recipe(g, 0, 0, 0, "missing-domain")
        restricted = replace(unknown, provider=replace(unknown.provider, activation_domain=strict))
        # A synthetic broader domain tests routing, with no KL1 capability implied.
        alternate = replace(unknown, provider=replace(unknown.provider, name="test-wider",
                            image_sha256=digest("test-wider"),
                            activation_domain=ActivationRange(1, 0x5F800000)))
        options = [entry(g, restricted, 1), entry(g, unknown, 2)]
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(g, options)
        with self.assertRaisesRegex(ValueError, "activation"):
            restricted.provider.tiles(l, l.shards[0])
        self.assertEqual(select(g, options + [entry(g, alternate, 3)]).regions, (alternate,))
        self.assertEqual(alternate.provider.precision.scale_subnormals, "preserve")
        missing = replace(g, layers=(replace(l, input_range=None),))
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(missing, [entry(missing, alternate, 3)])
        normal = replace(g, layers=(replace(l, input_range=strict),))
        with self.assertRaisesRegex(ValueError, "stale"):
            select(normal, [entry(g, alternate, 3)])
        self.assertEqual(select(normal, [entry(normal, restricted, 1)]).regions, (restricted,))

    def test_resident_collision_filters_only_the_incompatible_offer(self):
        g = replace(self.graph, layers=(self.a,), target_pd=0)
        spec = Entry("projection", "cl", 0, 4, 16, (1, 1, 1, 2, 2))
        resident = Binding(0, spec, digest("old"))
        a = recipe(g, 0, 0, 0, "new")
        upload_sha = digest("new-upload")
        a = replace(a, provider=replace(a.provider, entry=spec, upload_sha256=upload_sha))
        other = replace(spec, symbol="projection_v2")
        b = replace(a, provider=replace(a.provider, entry=other))
        cheap = entry(g, a, 1)
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            select(g, [cheap], resident_bindings=(resident,))
        with self.assertRaisesRegex(ValueError, "stale"):
            select(g, [(b, cheap[1])])
        plan = select(g, [cheap, entry(g, b, 4)], resident_bindings=(resident,))
        self.assertEqual(plan.regions, (b,))
        self.assertEqual(plan.bindings, (Binding(0, other, upload_sha),))
        check_bound(plan.bindings[0], Binding(0, other, upload_sha))
        with self.assertRaisesRegex(ValueError, "observed"):
            check_bound(plan.bindings[0], resident)
        free = select(g, [cheap], resident_bindings=(replace(resident, owner=1),))
        self.assertEqual(free.regions, (a,))

    def test_steps_cannot_rebind_one_export_to_another_payload(self):
        g = replace(self.graph, layers=(self.a, self.a), target_pd=0)
        spec = Entry("projection", "cl", 0, 4, 16, (1, 1, 1, 2, 2))
        a = recipe(g, 0, 0, 0, "first")
        a = replace(a, provider=replace(a.provider, entry=spec, upload_sha256=digest("first-upload")))
        b = replace(a, index=1)
        self.assertEqual(len(select(g, [entry(g, a, 1), entry(g, b, 1)]).bindings), 1)
        b = replace(b, provider=replace(b.provider, upload_sha256=digest("other-upload")))
        with self.assertRaisesRegex(ValueError, "conflicting image"):
            select(g, [entry(g, a, 1), entry(g, b, 1)])

    def test_replay_requires_explicit_entry_even_for_pinned_cost(self):
        g = replace(self.graph, layers=(self.a,), target_pd=0)
        a = recipe(g, 0, 0, 0, "unbound")
        q = Quote(a.key(g), (3,), 0, receipt="a"*64)
        with self.assertRaisesRegex(ValueError, "explicit image entry"):
            select(g, [(a, q)], reviewed=frozenset({digest(q)}))
