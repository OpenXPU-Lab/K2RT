# SPDX-License-Identifier: Apache-2.0
"""Exercise all D128 dot/merge launch arrangements without a native library."""

from hashlib import sha256
import unittest

from compiler.v04.commands import Launch, Wait
from tensor.kl1_hpc_attn_dot import run as dot
from tensor.kl1_hpc_split.run import GUARD
from tensor.kl1_hpc_split128.contract import Shape, metadata
from tensor.kl1_hpc_split128_many.contract import scratch_span


class HostOwner:
    def __init__(self, pd):
        self.pd = pd
        self.extents = {}
        self.uploaded = {}
        self.images = {}

    def allocate(self, owner, slot, size):
        if owner != self.pd or (owner, slot) in self.extents:
            raise ValueError("unexpected allocation owner or duplicate slot")
        self.extents[owner, slot] = size

    def upload(self, view, payload):
        if view.size != len(payload) or view.size != self.extents[view.owner, view.allocation]:
            raise ValueError("incorrect guarded input size")
        self.uploaded[view.allocation] = payload

    def bind(self, pd, spec, identity, payload, *, engine):
        if pd != self.pd or engine != "cl" or identity != dict(pc=0, sha256=sha256(payload).hexdigest()):
            raise ValueError("unexpected image binding")
        self.images[spec.symbol] = payload

    def prevalidate(self, chain):
        split, merge, end = chain
        if not isinstance(split, Launch) or not isinstance(merge, Launch) or end != Wait(self.pd):
            raise ValueError("unexpected graph order")
        if split.arguments[4] != merge.arguments[0] or any(launch.kernel.symbol not in self.images for launch in (split, merge)):
            raise ValueError("missing producer or image")


class AttentionDotTests(unittest.TestCase):
    def test_each_arm_preserves_the_same_resident_input_and_merge_view(self):
        images = {name: name.encode() for name in dot.SYMBOLS}
        for pd in (0, 1):
            for heads, shift in ((1, 6), (4, 4)):
                with self.subTest(pd=pd, heads=heads, shift=shift):
                    shape = Shape(1, heads, 1, 17, 3, 1)
                    data = (*(bytes(size) for size in shape.spans[:3]), metadata(shape, (17,), (2, 0)))
                    owner = HostOwner(pd)
                    guarded, chains = dot.setup(owner, pd, shape, shift, data, images, "ABCDEF")
                    self.assertEqual(len(guarded), 6)
                    self.assertEqual([owner.uploaded[i] for i in range(4)], [GUARD + payload + GUARD for payload in data])
                    self.assertEqual(guarded[4].size - 2 * len(GUARD), scratch_span(shape, shift))
                    for arm, (split_name, merge_name) in dot.ARMS.items():
                        split, merge, wait = chains[arm]
                        self.assertEqual((split.kernel.symbol, merge.kernel.symbol), (dot.SYMBOLS[split_name], dot.SYMBOLS[merge_name]))
                        self.assertEqual((split.owner, merge.owner, wait.owner), (pd, pd, pd))
                        self.assertEqual(split.arguments[:4], chains["A"][0].arguments[:4])
                        self.assertEqual((split.arguments[-1], merge.arguments[-1]), (shift, shift))
                        self.assertEqual(split.arguments[4], merge.arguments[0])

    def test_truncated_resident_input_is_rejected_on_host(self):
        shape = Shape(1, 1, 1, 17, 3, 1)
        inputs = tuple(bytes(size - 1 if i == 1 else size) for i, size in enumerate(shape.spans[:4]))
        images = {name: name.encode() for name in dot.SYMBOLS}
        with self.assertRaisesRegex(ValueError, "guarded input size"):
            dot.setup(HostOwner(0), 0, shape, 6, inputs, images, "ABCDEF")


if __name__ == "__main__":
    unittest.main()
