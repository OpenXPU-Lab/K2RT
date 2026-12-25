# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, replace
from io import BytesIO
from struct import pack, pack_into
from types import SimpleNamespace
import unittest

from .commands import BUFFER, U32, Copy, Kernel, Launch, Signature, View, Wait
from .packed_residual15 import PACK
from .paired_graph15 import UPLOAD_CHUNK, lower, shape_projection, template
from .q8_simd_v2 import KERNELS as ORDERED
from .program import ROWS
from .q8_panel import Packing, PanelShape
from .split import SplitWeight


K = N = 2048
ROW = K // 32 * 34
WEIGHTS = N * ROW
SIMD = Kernel(Signature("ordered_q8", (), ()), "test_ordered_q8", (BUFFER,) * 3 + (U32,) * 4,
              4, 16, frozenset(), lambda args: (args[0]*args[1]//32*34, args[1]*args[2]*4, args[0]*args[2]*4))
CONTRACT = SimpleNamespace(KERNELS=(SIMD,))


@dataclass(frozen=True)
class Weight:
    file_offset: int
    view: View


@dataclass(frozen=True)
class Step:
    tokens: int
    commands: tuple
    io: dict


class Mock:
    def __init__(self, capacities):
        self.allocations = {key: bytearray(size) for key, size in capacities.items()}
        self.downloads = []

    def upload(self, view, data):
        assert view.size == len(data) <= UPLOAD_CHUNK
        body = self.allocations[view.owner, view.allocation]
        body[view.offset:view.offset+view.size] = data

    def download(self, view):
        self.downloads.append(view)
        return bytes(self.allocations[view.owner, view.allocation][view.offset:view.offset+view.size])


def fixture():
    a, b = View(0, 0, 0, WEIGHTS//2), View(0, 0, WEIGHTS//2, WEIGHTS//2)
    packed = View(0, 0, 0, WEIGHTS)
    # The packed view is contiguous in HBM but its GGML row fragments have
    # separate file origins. The second is a right-hand original weight slice.
    halves = (Weight(128, a), SplitWeight(WEIGHTS + 512, b, View(0, 3, 0, WEIGHTS),
                                        PanelShape(N, K), N//2, N//2))
    panels = tuple(Packing(v, v, PanelShape(N//2, K)) for v in (a, b))
    x, y = (View(0, 1, offset, K*4) for offset in (0, K*4))
    launch = Launch(0, SIMD, (packed, x, y, N, K, 1, N))
    step = Step(1, (launch, Wait(0), Copy(y, View(1, 0, 0, N*4))), {})
    caps = {(0, 0): WEIGHTS, (0, 1): K*8, (1, 0): N*4}
    return step, caps, halves, panels


class PairedGraph15(unittest.TestCase):
    def test_standalone_program(self):
        step, caps, weights, panels = fixture()
        plan = lower((step,), caps, weights, panels, CONTRACT, preserve_first=False)
        self.assertEqual(plan.summary()["expected"][0]["replaced"], [1, 0])
        self.assertTrue(plan.status_steps[0])
        with self.assertRaises(ValueError):
            lower((step,), caps, weights, panels, CONTRACT, preserve_first=0)

    def test_fanout_materializes_original_destination_and_reuses_storage(self):
        step, caps, weights, panels = fixture()
        prefill = replace(step, tokens=28)
        terminal = replace(step, io={"logits": step.commands[0].arguments[2]})
        plan = lower((prefill, step, step, terminal), caps, weights, panels, CONTRACT)
        self.assertIs(plan.steps[0], prefill)
        self.assertIs(plan.steps[3], terminal)
        self.assertEqual(plan.steps[1].commands[-2:], step.commands[-2:])
        self.assertEqual(plan.steps[1].commands, plan.steps[2].commands)
        self.assertEqual(len(plan.constants), 1)
        self.assertEqual(len(plan.summary()["added_arenas"]), 1)
        self.assertEqual(plan.inventory[1]["physical_launches"], [7, 0])
        self.assertEqual(plan.inventory[1]["replaced"], [1, 0])
        target = step.commands[0].arguments[2]
        self.assertEqual([cmd.arguments[2] for cmd in plan.steps[1].commands
                          if isinstance(cmd, Launch) and cmd.kernel == ROWS], [target])
        expected = ((128, WEIGHTS//2), (WEIGHTS + 512 + (N//2)*ROW, WEIGHTS//2))
        self.assertEqual(plan.constants[0].constant.fragments, expected)
        self.assertEqual(plan.summary(), lower((prefill, step, step, terminal), caps, weights, panels, CONTRACT).summary())

    def test_weight_upload_counts_and_batched_status_and_guard_negatives(self):
        step, caps, weights, panels = fixture()
        plan = lower((step, step), caps, weights, panels, CONTRACT)
        mock = Mock({key: size for key, size in plan.capacities.items() if key not in caps})
        fragments = plan.constants[0].constant.fragments
        raw = bytearray(fragments[-1][0]+fragments[-1][1])
        for index, (offset, size) in enumerate(fragments, 1):
            block = pack("<e", 0.125*index)+bytes([index])*32
            raw[offset:offset+size] = block * (size//34)
        self.assertEqual(plan.upload(mock, BytesIO(raw)), plan.summary()["uploaded_bytes"])
        paired_product = next(op for op in plan.steps[1].commands
                              if isinstance(op, Launch) and op.kernel.symbol == "k2rt_block8")
        codes, scale = map(mock.download, paired_product.arguments[1:3])
        k_slice = 1024
        second_codes = (N//2)*k_slice
        second_scale = (N//2)*(k_slice//32)*2
        self.assertEqual((codes[0], codes[second_codes]), (1, 2))
        self.assertEqual((scale[:2], scale[second_scale:second_scale+2]), (pack("<e", 0.125), pack("<e", 0.25)))
        with self.assertRaisesRegex(ValueError, "PACK or ADD"):
            plan.check(mock)
        for status in plan.status_steps[1]:
            data = mock.allocations[status.view.owner, status.view.allocation]
            for offset in status.error_offsets:
                pack_into("<I", data, status.view.offset+offset, 0)
        mock.downloads.clear()
        self.assertEqual(plan.check(mock), plan.summary()["status_download_bytes"])
        self.assertEqual(mock.downloads, list(plan.status_views))
        self.assertEqual(plan.check_guards(mock), plan.summary()["guards_download_bytes"])
        guard, expected = plan.guards[-1]
        self.assertEqual(mock.download(guard), expected)
        mock.allocations[guard.owner, guard.allocation][guard.offset] ^= 1
        with self.assertRaisesRegex(ValueError, "allocation guard"):
            plan.check_guards(mock)
        with self.assertRaisesRegex(ValueError, "truncated"):
            plan.upload(mock, BytesIO(bytes(fragments[-1][0]+1)))

    def test_partial_packing_padded_output_and_provider_slot_limit(self):
        step, caps, weights, panels = fixture()
        for broken in ((panels[0],), (replace(panels[0], shape=PanelShape(N//2, K//2)), panels[1])):
            plan = lower((step, step), caps, weights, broken, CONTRACT)
            self.assertEqual(plan.steps, (step, step))
            self.assertEqual(plan.summary()["uploaded_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "allocation limit"):
            lower((step, step), caps | {(0, ident): 64 for ident in range(2, 32)}, weights, panels, CONTRACT)
        self.assertEqual(len(template(K, N).projection.initial), 0)

    def test_prefill_and_multiple_domain_queues_remain_in_order(self):
        step, caps, weights, panels = fixture()
        remote_weight = View(1, 1, 0, WEIGHTS)
        peer_src, peer_dst = View(1, 2, 0, K*4), View(1, 3, 0, N*4)
        peer = Launch(1, SIMD, (remote_weight, peer_src, peer_dst, N, K, 1, N))
        step = replace(step, commands=(step.commands[0], peer, Wait(0), Wait(1), step.commands[-1]))
        caps.update({(1, 1): WEIGHTS, (1, 2): K*4, (1, 3): N*4})
        weights = (*weights, Weight(8, remote_weight))
        panels = (*panels, Packing(remote_weight, remote_weight, PanelShape(N, K)))
        plan = lower((step, step), caps, weights, panels, CONTRACT)
        self.assertEqual([op.owner for op in plan.steps[1].commands if isinstance(op, Launch) and op.kernel == PACK],
                         [0, 0, 1, 1])
        self.assertEqual(plan.steps[1].commands[-3:], step.commands[-3:])
        self.assertEqual(plan.inventory[1]["physical_launches"], [7, 7])

    def test_n6144_two_panels_replace_only_the_original_output_span(self):
        n = 6144
        packed, source, target = View(0, 0, 0, n*ROW), View(0, 1, 0, K*4), View(0, 2, 64, n*4)
        original = Launch(0, SIMD, (packed, source, target, n, K, 1, n))
        step = Step(1, (original, Wait(0)), {})
        caps = {(0, 0): packed.size, (0, 1): source.size, (0, 2): target.offset+target.size}
        plan = lower((step, step), caps, (Weight(64, packed),),
                     (Packing(packed, packed, PanelShape(n, K)),), CONTRACT)
        destinations = [cmd.arguments[2] for cmd in plan.steps[1].commands
                        if isinstance(cmd, Launch) and cmd.kernel == ROWS]
        self.assertEqual(destinations, [replace(target, size=4096*4),
                                        replace(target, offset=target.offset+4096*4, size=2048*4)])
        self.assertEqual(plan.inventory[1]["physical_launches"], [12, 0])

    def test_different_step_coverage_requires_the_completed_index(self):
        step, caps, weights, panels = fixture()
        second = replace(step, commands=(step.commands[0], *step.commands))
        plan = lower((step, step, second), caps, weights, panels, CONTRACT)
        mock = Mock({key: count for key, count in plan.capacities.items() if key not in caps})
        for view, payload in plan.fixed:
            mock.upload(view, payload)
        for status in plan.status_steps[1]:
            memory = mock.allocations[status.view.owner, status.view.allocation]
            for offset in status.error_offsets:
                pack_into("<I", memory, status.view.offset+offset, 0)
        with self.assertRaisesRegex(ValueError, "completed step index"):
            plan.check(mock)
        self.assertEqual(plan.check(mock, 1), plan.summary()["status_download_bytes"])
        with self.assertRaisesRegex(ValueError, "PACK or ADD"):
            plan.check(mock, 2)

    def test_all_panels_admits_the_fused_pair_of_n256_panels(self):
        n = 512
        parts = (View(0, 0, 0, 256*ROW), View(0, 0, 256*ROW, 256*ROW))
        weight = View(0, 0, 0, n*ROW)
        src, dst = View(0, 1, 0, K*4), View(0, 2, 0, n*4)
        cmd = Launch(0, ORDERED[0], (weight, src, dst, n, K, 1, n))
        step = Step(1, (cmd, Wait(0)), {})
        caps = {(0, 0): weight.size, (0, 1): src.size, (0, 2): dst.size}
        weights = (Weight(64, parts[0]), Weight(1 << 24, parts[1]))
        packing = tuple(Packing(view, view, PanelShape(256, K)) for view in parts)
        contract = SimpleNamespace(KERNELS=ORDERED)
        self.assertEqual(lower((step, step), caps, weights, packing, contract).steps[1], step)
        plan = lower((step, step), caps, weights, packing, contract, all_panels=True)
        self.assertIs(plan.steps[0], step)
        self.assertEqual(plan.inventory[1]["replaced"], [1, 0])
        self.assertEqual(plan.constants[0].constant.fragments, ((64, 256*ROW), (1 << 24, 256*ROW)))

    def test_all_panels_resolves_a_complete_slice_within_one_packing(self):
        declared = View(0, 0, 0, N*ROW)
        sliced = replace(declared, offset=256*ROW, size=512*ROW)
        x, y = View(0, 1, 0, K*4), View(0, 2, 64, 512*4)
        step = Step(1, (Launch(0, ORDERED[0], (sliced, x, y, 512, K, 1, N)), Wait(0)), {})
        caps = {(0, 0): declared.size, (0, 1): x.size, (0, 2): y.offset+y.size}
        plan = lower((step, step), caps, (Weight(64, declared),), (Packing(declared, declared, PanelShape(N, K)),),
                     SimpleNamespace(KERNELS=ORDERED), all_panels=True)
        self.assertEqual(plan.constants[0].constant.fragments, ((64+sliced.offset, sliced.size),))
        target, = (cmd.arguments[2] for cmd in plan.steps[1].commands
                   if isinstance(cmd, Launch) and cmd.kernel == ROWS)
        self.assertEqual(target, y)

    def test_terminal_halves_keep_contiguous_output_and_bounded_peaks(self):
        n = 65280
        pw = (View(0, 0, 0, n*ROW), View(1, 0, 0, n*ROW))
        x = (View(0, 1, 0, K*4), View(1, 1, 0, K*4))
        y = (View(0, 2, 128, n*4), View(1, 2, 64, n*4))
        output = View(0, 2, y[0].offset, n*8)
        copies = (Copy(x[0], x[1]), Copy(y[1], replace(y[0], offset=y[0].offset + n*4)))
        pair = tuple(Launch(pd, ORDERED[0], (pw[pd], x[pd], y[pd], n, K, 1, (2-pd)*n))
                     for pd in (0, 1))
        step = Step(1, (copies[0], *pair, Wait(0), Wait(1), copies[1]), {"exposed": output})
        capacities = {(pd, 0): n*ROW for pd in (0, 1)}
        capacities.update({(v.owner, v.allocation): v.offset+v.size for v in (*x, output, y[1])})
        start = 4096
        full = PanelShape(2*n, K)
        weights = tuple(SplitWeight(start, pw[pd], View(pd, 0, 0, 2*n*ROW), full, pd*n, n)
                        for pd in (0, 1))
        packing = tuple(Packing(v, v, PanelShape(n, K)) for v in pw)
        contract = SimpleNamespace(KERNELS=ORDERED)
        self.assertEqual(lower((step, step), capacities, weights, packing, contract).steps[1], step)
        plan = lower((step, step), capacities, weights, packing, contract, all_panels=True)
        self.assertIs(plan.steps[0], step)
        self.assertEqual(plan.inventory[1]["replaced"], [1, 1])
        self.assertEqual(plan.inventory[1]["paired_parts"], [16, 16])
        self.assertEqual(plan.inventory[1]["physical_launches"], [112, 112])
        self.assertEqual(plan.steps[1].commands[-3:], step.commands[-3:])
        self.assertEqual(plan.steps[1].commands[0], copies[0])
        for pd in (0, 1):
            shards = [u.constant for u in plan.constants if u.constant.owner == pd]
            width = [4096]*15 + [3840]
            self.assertEqual([fragment.n for fragment in shards], width)
            self.assertEqual(sum(u.n for u in shards), n)
            self.assertEqual([u.fragments for u in shards],
                             [((start + (pd*n+i*4096)*ROW, count*ROW),) for i, count in enumerate(width)])
            actual = [cmd.arguments[2] for cmd in plan.steps[1].commands
                      if isinstance(cmd, Launch) and cmd.owner == pd and cmd.kernel == ROWS]
            expected = [replace(y[pd], offset=y[pd].offset+i*4096*4, size=count*4)
                        for i, count in enumerate(width)]
            self.assertEqual(actual, expected)
        self.assertEqual(len(plan.status_views), 2)
        self.assertLess(max(upload.view.size for upload in plan.constants), 10 << 20)
        # A declaration covering only part of the first output cannot admit it.
        limited = replace(step, io={"exposed": replace(output, size=y[0].size-64)})
        limited_plan = lower((step, limited), capacities, weights, packing, contract, all_panels=True)
        self.assertEqual(limited_plan.inventory[1]["replaced"], [0, 1])

    def test_bounded_n_preserves_monolithic_weights_for_each_k_slice(self):
        n = 8192
        half = n//2
        data = b"".join((pack("<e", index*0.125)+bytes([index])*32) * (half*K//32)
                        for index in (1, 2))
        packed, x, y = View(0, 0, 0, len(data)), View(0, 1, 0, K*4), View(0, 2, 0, n*4)
        caps = {(0, 0): packed.size, (0, 1): x.size, (0, 2): y.size}
        step = Step(1, (Launch(0, ORDERED[0], (packed, x, y, n, K, 1, n)), Wait(0)), {"result": y})
        plan = lower((step, step), caps, (Weight(0, packed),), (Packing(packed, packed, PanelShape(n, K)),),
                     SimpleNamespace(KERNELS=ORDERED), all_panels=True)
        mock = Mock({key: length for key, length in plan.capacities.items() if key not in caps})
        plan.upload(mock, BytesIO(data))
        monolithic = shape_projection(K, n, data)
        old = [cmd for cmd in monolithic.commands if cmd.kernel.symbol == "k2rt_block8"]
        new = [cmd for cmd in plan.steps[1].commands
               if isinstance(cmd, Launch) and cmd.kernel.symbol == "k2rt_block8"]
        for expected, observed in zip((old[0], old[2], old[1], old[3]), new, strict=True):
            self.assertEqual(expected.arguments[4:], observed.arguments[4:])
            for view, relocated in zip(expected.arguments[1:3], observed.arguments[1:3], strict=True):
                self.assertEqual(mock.download(relocated), monolithic.initial[view.offset:view.offset+view.size])


if __name__ == "__main__":
    unittest.main()
