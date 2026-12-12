import ctypes
from dataclasses import dataclass, replace
import unittest
from unittest.mock import patch

from . import chunk_stack as chunks
from .commands import Copy, Launch, View, Wait, check_launch
from .matrix import FC, SCAN, SIX, TRIPLE
from .stacked import PRODUCT, REDUCE, initialize


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


def fixture(n=65280, rows=1, pd=0, offset=64):
    k = chunks.K
    v = lambda slot, size, start=0: View(pd, slot, start, size)
    x, stats = v(0, 4 * rows * k), v(1, 4096)
    meta = v(2, 256)
    planes = tuple(v(3, 32 * k, i * 32 * k) for i in range(3))
    weight = v(4, 3 * n * k + 192, offset)
    plane_bytes = 4 * 32 * n
    workspace = v(5, 6 * (plane_bytes + 64))
    parts = tuple(v(5, plane_bytes, 384 + i * plane_bytes) for i in range(6))
    y = v(6, 4 * rows * n, 64)
    commands = (
        Launch(pd, SCAN, (x, stats, rows * k)), Launch(pd, TRIPLE, (x, stats, *planes, meta, k, rows, 32)),
        Launch(pd, FC, (replace(planes[0], size=96 * k), replace(meta, size=192), weight, workspace, 32, n, k, 6)),
        Launch(pd, SIX, (*parts, y, n * rows)), Wait(pd),
    )
    caps = {(pd, i): size for i, size in enumerate((x.size, stats.size, meta.size, 96 * k,
                                                   weight.size + offset, workspace.size, y.size + y.offset))}
    return Step(commands, {}), caps, weight, y


class UploadRecorder:
    session = 7

    def __init__(self, view):
        self.view = view
        self.data = bytearray(view.size)
        self.writes = []
        self.initialized = {}

    def upload(self, view, data):
        self.initialized[view] = data

    def location(self, view):
        return view.owner, view.allocation, view.offset

    def call(self, name, session, pd, allocation, offset, address, size):
        assert (name, session, pd, allocation) == ("upload", self.session, self.view.owner, self.view.allocation)
        begin = offset - self.view.offset
        assert 0 <= begin <= begin + size <= len(self.data)
        self.data[begin:begin + size] = ctypes.string_at(address, size)
        self.writes.append((begin, size))


class ChunkStackTest(unittest.TestCase):
    def test_two_domains_split_real_width_and_keep_scales_in_place(self):
        a, caps, w0, y0 = fixture()
        b, peer, w1, y1 = fixture(pd=1)
        self.assertEqual(w0.size, w1.size)
        step = Step(a.commands + b.commands, {"y0": y0, "y1": y1})
        old = caps | peer
        lowered, new, layouts = chunks.transform((step,), old, 9)
        self.assertEqual(set(layouts), {w0, w1})
        self.assertTrue(all(new[key] == value for key, value in old.items()))
        self.assertEqual(len(new) - len(old), 4)
        cmds = lowered[0].commands
        self.assertEqual([c.arguments[-1] for c in cmds if isinstance(c, Launch) and c.kernel == TRIPLE], [1, 1])
        for original, full, output in ((a, w0, y0), (b, w1, y1)):
            pd = full.owner
            active = [c for c in cmds if c.owner == pd and isinstance(c, Launch)]
            products = [c for c in active if c.kernel == PRODUCT]
            final = [c for c in active if c.kernel == REDUCE]
            self.assertFalse(any(c.kernel in (FC, SIX) for c in active))
            self.assertEqual(layouts[full].channels_per_chunk, 32640)
            old_scratch = original.commands[2].arguments[3]
            self.assertTrue(all(c.arguments[3].allocation == old_scratch.allocation for c in products))
            self.assertEqual([c.arguments[7] for c in products], [97920, 97920])
            self.assertEqual([c.arguments[2].offset for c in products], [full.offset, full.offset + full.size // 2 - 96])
            self.assertEqual([c.arguments[3] for c in final], [replace(output, offset=output.offset + i * 32640 * 4,
                                                                       size=32640 * 4) for i in range(2)])
            self.assertEqual([c.arguments[2] for c in final], [replace(full, offset=full.offset + full.size - 192,
                                                                      size=192)] * 2)
            self.assertEqual([c.arguments[-1] for c in final], [9, 9])
            for c in products + final:
                check_launch(c, c.kernel, new)
        self.assertEqual([c.owner for c in cmds if isinstance(c, Wait)], [0, 1])
        native = UploadRecorder(w0)
        initialize(native, (cmds,))
        self.assertEqual(sorted((v.owner, v.size) for v in native.initialized), [(0, 128), (0, 65536), (1, 128), (1, 65536)])

    def test_distinct_calls_with_same_weight_can_share_only_one_layout(self):
        step, caps, weight, _ = fixture(130560)
        lowered, new, layouts = chunks.transform((step, step), caps, 6)
        self.assertEqual(len(layouts), 1)
        self.assertEqual(layouts[weight].channels_per_chunk, 43520)
        self.assertEqual(lowered[0], lowered[1])
        self.assertEqual(sum(c.kernel == REDUCE for c in lowered[0].commands if isinstance(c, Launch)), 3)
        self.assertGreater(len(new), len(caps))

    def test_multiline_or_excluded_weight_stays_entirely_original(self):
        m1, caps1, weight, _ = fixture()
        multi, caps2, shared, _ = fixture(rows=4)
        self.assertEqual(weight, shared)
        caps = {key: max(value, caps2[key]) for key, value in caps1.items()}
        self.assertEqual(chunks.transform((m1, multi), caps, 9), ((m1, multi), caps, {}))
        self.assertEqual(chunks.transform((m1,), caps1, 9, excluded_weights={weight}), ((m1,), caps1, {}))

    def test_ordinary_peer_consumer_of_the_same_activation_preserves_original_planes(self):
        wide, caps, weight, _ = fixture()
        narrow, _, _, _ = fixture(3072)
        narrow_product, narrow_merge = narrow.commands[2:4]
        narrow_weight = replace(narrow_product.arguments[2], allocation=8)
        caps[0, 8] = narrow_weight.offset + narrow_weight.size
        narrow_product = replace(narrow_product, arguments=(*narrow_product.arguments[:2], narrow_weight,
                                                             *narrow_product.arguments[3:]))
        mixed = replace(wide, commands=(*wide.commands[:-1], narrow_product, narrow_merge, wide.commands[-1]))
        lowered, _, layouts = chunks.transform((mixed,), caps, 9)
        self.assertEqual(set(layouts), {weight})
        cmds = lowered[0].commands
        encoders = [c for c in cmds if isinstance(c, Launch) and c.kernel == TRIPLE]
        self.assertEqual([c.arguments[-1] for c in encoders], [32, 1])
        self.assertNotEqual(encoders[0].arguments[5].allocation, encoders[1].arguments[5].allocation)
        self.assertIn(narrow_product, cmds)
        self.assertIn(narrow_merge, cmds)

    def test_partial_copy_of_weight_or_io_alias_blocks_conversion(self):
        step, caps, weight, _ = fixture()
        source = replace(weight, size=64)
        target = View(1, 9, 0, 64)
        caps[1, 9] = 64
        for blocked in (replace(step, commands=(*step.commands, Copy(source, target))), replace(step, io={"alias": source})):
            self.assertEqual(chunks.transform((blocked,), caps, 9), ((blocked,), caps, {}))

    def test_live_original_products_prevent_reusing_the_workspace(self):
        step, caps, _, _ = fixture()
        original_workspace = step.commands[2].arguments[3]
        source = replace(original_workspace, offset=original_workspace.size - 64, size=64)
        target = View(1, 9, 0, 64)
        caps[1, 9] = 64
        live = replace(step, commands=(*step.commands, Copy(source, target)))
        self.assertEqual(chunks.transform((live,), caps, 9), ((live,), caps, {}))

    def test_input_view_must_be_valid_before_any_new_scratch_exists(self):
        step, caps, _, _ = fixture()
        cmds = list(step.commands)
        merge = cmds[3]
        forged = replace(merge.arguments[-2], allocation=max(i for _, i in caps) + 1)
        cmds[3] = replace(merge, arguments=(*merge.arguments[:6], forged, merge.arguments[-1]))
        with self.assertRaisesRegex(ValueError, "out-of-bounds"):
            chunks.transform((replace(step, commands=tuple(cmds)),), caps, 9)

    def test_upload_reorders_whole_planes_and_copies_maxima_once(self):
        # Scale down K and the shape bounds to exercise exactly the same byte
        # permutation and pointer upload ABI with a small CPU-only fixture.
        with patch.multiple(chunks, K=2, MAX_N=128, MAX_CHUNK=64):
            n, block, k, limit = 128, 64, 2, 17
            plane = n * k
            rows = tuple(bytes((i * 7 + p * 23) % 256 for i in range(plane)) for p in range(3))
            scales = bytes((255 - i) for i in range(192))
            raw = b"".join(rows) + scales
            packed = ctypes.create_string_buffer(raw, len(raw))
            view = View(1, 7, 128, len(raw))
            layout = chunks.ChunkLayout(n, block, replace(view, size=3 * plane))
            native = UploadRecorder(view)
            chunks.upload_chunks(native, view, packed, limit, layout)
            expected = b"".join(p[i:i + block * k] for i in range(0, plane, block * k) for p in rows) + scales
            self.assertEqual(bytes(native.data), expected)
            self.assertEqual(sum(size for _, size in native.writes), view.size)
            self.assertTrue(all(size <= limit for _, size in native.writes))
            self.assertEqual(sorted(begin for begin, _ in native.writes), [begin for begin, _ in native.writes])
            with self.assertRaises(ValueError):
                chunks.upload_chunks(native, view, packed, 0, layout)


if __name__ == "__main__":
    unittest.main()
