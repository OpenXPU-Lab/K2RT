# SPDX-License-Identifier: Apache-2.0
"""Exact K32 arithmetic and fail-closed admission controls."""
import random
from struct import pack, unpack
import unittest
from unittest.mock import patch

from compiler.v04 import reduce11
from compiler.v04.packed_graph import compile_card
from compiler.v04.packed_math import pack_activation_codes, prepare_weights
from compiler.v04.reduce11 import EXACT_TREE, ORDERED, SHARED_SCALE, bound_spans, choose, compact_spans
from compiler.v04.reduce11 import _scalar_proof, _uniform_proof, _vector_proof


class UniformProof(unittest.TestCase):
    def test_per_lane_grid_and_padding(self):
        for mode in (16, 18, 19):
            for groups in (2, 3, 17, 32):
                shape = (1, 128, groups, mode, 1)
                _, w_size, _, _ = compact_spans(shape)
                data = random.Random(mode + groups).randbytes(w_size)
                factors = pack("<32e", *([0.5, 1., 2., 4.] * 8))
                scales = factors * (4 * groups)
                self.assertEqual(_uniform_proof(shape, data, scales),
                                 _scalar_proof(shape, data, scales, True))
                self.assertIsNone(_uniform_proof(shape, data, scales[:-2] + pack("<e", 1.)))
                self.assertIsNone(_uniform_proof(shape, data, bytes(len(scales))))
                self.assertEqual(_uniform_proof(shape, bytes(len(data)), bytes(len(scales))),
                                 (0, pack("<e", 1.) * 128))

    def test_irregular_and_exactness_boundary(self):
        shape = (1, 128, 32, 16, 1)
        _, size, _, _ = compact_spans(shape)
        data = b"\x80" * size
        scales = pack("<32e", *([1.5, 1., 0.75, 4.] * 8)) * 128
        self.assertIsNone(_uniform_proof(shape, data, scales))
        self.assertEqual(choose(shape, data, scales, allow_mac_acc=True).shape[-1], ORDERED)


def f32(value):
    return unpack("<f",pack("<f",value))[0]


def folds(dots,scales):
    terms = [f32(dot*scale) for dot,scale in zip(dots,scales,strict=True)]
    sequential = terms[0]
    for value in terms[1:]:
        sequential = f32(sequential+value)
    tree = terms[:]
    while len(tree)>1:
        half = len(tree)//2
        tree = [f32(a+b) for a,b in zip(tree[:half],tree[-half:],strict=True)] + tree[half:len(tree)-half]
    return pack("<f",sequential),pack("<f",tree[0])


def q4_fixture(groups,scales):
    shape = (1,128,groups,19,ORDERED)
    _,w_size,_,_ = compact_spans(shape)
    table = b"".join(pack("<e",scales[g])*32 for _ in range(4) for g in range(groups))
    return shape,bytes([0x78])*w_size,table


class ReductionTests(unittest.TestCase):
    def test_odd_groups_and_cancellation_with_distinct_dyadic_scales(self):
        scales = [0.125,0.3125,-0.375,0.4375,0.0]
        shape,weights,packed = q4_fixture(len(scales),scales)
        decision = choose(shape,weights,packed)
        self.assertEqual(decision.shape[-1],EXACT_TREE)
        self.assertEqual(decision.scales,packed)
        rng = random.Random(11)
        for dots in ([8,-19,32,37,0],[16,8,-8,-20,0],[0,0,0,0,0],
                     *([rng.randrange(-1920,1921) for _ in scales] for _ in range(100))):
            left,right = folds(dots,scales)
            self.assertEqual(left,right)

    def test_rounding_counterexample_rejects_reordering(self):
        scales = [65504.0,2**-24,65504.0]
        shape,weights,packed = q4_fixture(len(scales),scales)
        self.assertEqual(choose(shape,weights,packed).shape[-1],ORDERED)
        left,right = folds([1024,1,-1024],scales)
        self.assertNotEqual(left,right)

    def test_shared_mode_requires_admission_and_preserves_compact_operands(self):
        shape,weights,scales = q4_fixture(8,[1/32]*8)
        self.assertEqual(choose(shape,weights,scales).shape[-1],EXACT_TREE)
        result = choose(shape,weights,scales,allow_mac_acc=True)
        self.assertEqual(result.shape[-1],SHARED_SCALE)
        self.assertEqual(result.scales,pack("<e",1/32)*128)
        self.assertEqual(compact_spans(result.shape),(compact_spans(shape)[0],len(weights),256,512))
        for dots in ([1024,-512,128,-192,7,-9,63,0],[i*4 for i in range(-4,4)]):
            left,_ = folds(dots,[1/32]*8)
            self.assertEqual(left,pack("<f",sum(dots)/32))

    def test_reject_drift_nonfinite_and_invalid_extent(self):
        shape,weights,scales = q4_fixture(8,[1/32]*8)
        changed = scales[:64]+pack("<e",1/16)+scales[66:]
        self.assertEqual(choose(shape,weights,changed,allow_mac_acc=True).shape[-1],EXACT_TREE)
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            choose(shape,weights,pack("<H",0x7c00)+scales[2:])
        with self.assertRaisesRegex(ValueError,"spans"):
            choose(shape,weights[:-1],scales)
        with self.assertRaises(ValueError):
            compact_spans((2,128,64,19,EXACT_TREE))
        with self.assertRaises(ValueError):
            compact_spans((1,128,32,16,EXACT_TREE))

    def test_vector_proof_matches_scalar_on_all_modes_and_scale_extremes(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        rng = random.Random(71)
        for mode, g in ((16,32), (18,64), (19,64)):
            shape = (1,128,g,mode,ORDERED)
            _, nw, ns, _ = compact_spans(shape)
            for w, s in ((bytes([0x88])*nw, pack("<e",65504.0)*(ns//2)),
                         (rng.randbytes(nw), pack("<e",1/32)*(ns//2)),
                         (rng.randbytes(nw), b"".join(pack("<H",rng.choice((0,1,0x8000,0x7bff,0xfbff)))
                                                       for _ in range(ns//2)))):
                self.assertEqual(_scalar_proof(shape,w,s,True),_vector_proof(np,shape,w,s,True))

    def test_runtime_plans_keep_uncalibrated_automatic_fallback(self):
        a = pack_activation_codes(bytes(96), 1, 96, 19, layout="compact")
        w = prepare_weights((pack("<e",1/32)+bytes([0xe1])*16)*3*113, 113, 96, 19)
        for policy, order in (("ordered",ORDERED), ("auto",ORDERED), ("tree",EXACT_TREE), ("shared",SHARED_SCALE)):
            domain, = compile_card(a, (w,), (0,), reduction=policy)
            launch = domain.commands[0]
            self.assertEqual(launch.arguments[-1], order)
            self.assertEqual(launch.arguments[2].size, 256*(1 if policy == "shared" else 3))
            if order != ORDERED:
                span = launch.kernel.pointer_spans
                self.assertIs(span, bound_spans(19,order))
                valid = launch.arguments[4:]
                self.assertEqual(span(valid),compact_spans(valid))
                for wrong in ((*valid[:3],16,order),(*valid[:3],19,ORDERED)):
                    with self.assertRaises(ValueError):
                        span(wrong)

    def test_cache_binds_content_policy_and_independent_row_geometry(self):
        shape,w,s = q4_fixture(3,[1/32]*3)
        changed_w = b"\xf0"+w[1:]
        changed_s = pack("<e",1/16)+s[2:]
        with patch.object(reduce11,"_PROOF_CACHE",reduce11.OrderedDict()), \
             patch.object(reduce11,"_prove",wraps=reduce11._prove) as proof:
            first = choose(shape,w,s)
            equal = choose((2,*shape[1:]),bytearray(w),bytearray(s))
            self.assertEqual(proof.call_count,1)
            self.assertEqual(equal.bound,first.bound)
            self.assertEqual(equal.shape,(2,128,3,19,EXACT_TREE))
            self.assertEqual(choose(shape,w,s,allow_mac_acc=True).shape[-1],SHARED_SCALE)
            self.assertEqual(choose(shape,changed_w,s).weights_sha256 != first.weights_sha256,True)
            self.assertEqual(choose(shape,w,changed_s).scale_sha256 != first.scale_sha256,True)
            self.assertEqual(proof.call_count,4)
            with self.assertRaises(ValueError):
                choose((32,*shape[1:]),w,s)
            self.assertEqual(proof.call_count,4)

    def test_cache_retains_only_bounded_certificates_and_shared_plane(self):
        shape,w,s = q4_fixture(3,[1/32]*3)
        _,_,inexact = q4_fixture(3,[65504,2**-24,65504])
        with patch.object(reduce11,"_PROOF_CACHE",reduce11.OrderedDict()), \
             patch.object(reduce11,"_PROOF_CACHE_LIMIT",2), \
             patch.object(reduce11,"_prove",wraps=reduce11._prove) as proof:
            for _ in range(2):
                self.assertEqual(choose(shape,w,inexact).shape[-1],ORDERED)
            self.assertEqual(proof.call_count,2)
            self.assertFalse(reduce11._PROOF_CACHE)
            first = choose(shape,w,s)
            shared = choose(shape,w,s,allow_mac_acc=True)
            self.assertEqual([entry[1] for entry in reduce11._PROOF_CACHE.values()],[None,shared.scales])
            self.assertEqual(len(shared.scales),2*shape[1])
            choose(shape,b"\x88"+w[1:],s)
            self.assertEqual(len(reduce11._PROOF_CACHE),2)
            self.assertEqual(choose(shape,w,s),first)
            self.assertEqual(proof.call_count,6)


if __name__ == "__main__":
    unittest.main()
