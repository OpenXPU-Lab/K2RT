"""Host-only regressions for wide lowering and the provider's three-call submission."""

import ctypes as c
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from . import matrix, stacked, wide
from .commands import Wait, check_launch
from .test_stacked import launches, lowered_fixture, modify


class WideLowering(unittest.TestCase):
    def test_join_keeps_fp32_extent_and_reduction(self):
        for owner, m, n, k in ((0, 2, 256, 128), (1, 28, 6144, 2048), (0, 32, 2048, 6144)):
            (raw,), caps, _, _ = lowered_fixture((owner, k, m, (n,)))
            (step,), caps = wide.transform((raw,), caps, 9)
            (joined,) = wide.join_rows((step,), caps)
            old, = launches(step, wide.PRODUCT)
            observed = replace(step, io={"max": replace(old.arguments[3], size=64)})
            with self.assertRaisesRegex(ValueError, "observable"):
                wide.join_rows((step, observed), caps)
            with self.assertRaisesRegex(ValueError, "unpaired"):
                wide.join_rows((replace(step, commands=(old,)),), caps)
            fc, = launches(joined, wide.PRODUCT)
            self.assertEqual(fc.arguments[:3], old.arguments[:3])
            self.assertEqual(fc.arguments[4:], (3, 1, 96, n*3, k, 1))
            self.assertEqual(fc.arguments[3], replace(old.arguments[3],
                             offset=old.arguments[3].offset+128, size=old.arguments[3].size-128))
            self.assertEqual(launches(step, wide.REDUCE), launches(joined, wide.REDUCE))
            with self.assertRaises(ValueError):
                wide.join_rows((joined,), caps)
            with self.assertRaises(ValueError):
                wide.spans((3, 3, 96, n*3, k, 1))

    def test_three_products_and_ordered_reduction_keep_original_views(self):
        for pd, m, n, k, terms in ((0, 2, 256, 2048, 6), (1, 28, 6144, 2048, 9),
                                   (1, 32, 2048, 6144, 9), (0, 13, 43680, 128, 6)):
            with self.subTest(pd=pd, m=m, n=n, k=k, terms=terms):
                (before,), caps, _, _ = lowered_fixture((pd, k, m, (n,)))
                (step,), lowered_caps = wide.transform((before,), caps, terms)
                old_fc, = launches(before, matrix.FC)
                product, = launches(step, wide.PRODUCT)
                reduce, = launches(step, wide.REDUCE)
                a, unit, w, out = product.arguments[:4]
                self.assertEqual(product.arguments[4:], (3, 1, 32, 3 * n, k, 3))
                self.assertEqual(a, old_fc.arguments[0])
                self.assertEqual(w, replace(old_fc.arguments[2], size=3 * n * k))
                self.assertEqual(unit.size, 128)
                self.assertEqual(out.size, 192 + 3 * 32 * 3 * n * 4)
                self.assertEqual(reduce.arguments, (replace(out, offset=192, size=out.size - 192),
                                                    old_fc.arguments[1],
                                                    replace(w, offset=w.offset + w.size, size=192),
                                                    before.io[pd, "y0"], n, m, terms))
                self.assertEqual(step.commands, (*before.commands[:-3], product, reduce, Wait(pd)))
                self.assertEqual(step.io, before.io)
                self.assertEqual({key: lowered_caps[key] for key in caps}, caps)
                self.assertEqual(lowered_caps.keys() - caps.keys(),
                                 {(pd, out.allocation), (pd, unit.allocation)})
                for op in (product, reduce):
                    check_launch(op, op.kernel, lowered_caps)

    def test_shared_activation_keeps_over_width_fallback_and_owner_scratch(self):
        steps, caps, _, _ = lowered_fixture((0, 6144, 13, (256, 43712, 2048)),
                                             (0, 6144, 1, (256,)),
                                             (1, 2048, 28, (1024,)))
        combined, caps = stacked.transform(steps, caps, 9)
        lowered, capacities = wide.transform(combined, caps, 9)
        prefill, decode, peer = lowered
        (fallback,) = launches(prefill, matrix.FC)
        self.assertEqual(fallback, launches(steps[0], matrix.FC)[1])
        self.assertEqual(launches(prefill, matrix.SIX), (launches(steps[0], matrix.SIX)[1],))
        self.assertEqual(decode, combined[1])
        self.assertEqual(launches(prefill, matrix.TRIPLE), launches(steps[0], matrix.TRIPLE))
        first, last = launches(prefill, wide.PRODUCT)
        (other,) = launches(peer, wide.PRODUCT)
        self.assertEqual(first.arguments[:2], last.arguments[:2])
        self.assertEqual(first.arguments[3].allocation, last.arguments[3].allocation)
        self.assertEqual(other.arguments[3].owner, 1)
        self.assertEqual(capacities[0, last.arguments[3].allocation], last.arguments[3].size)
        self.assertEqual(capacities[1, other.arguments[3].allocation], other.arguments[3].size)
        for step in lowered:
            for product in launches(step, wide.PRODUCT):
                check_launch(product, wide.PRODUCT, capacities)

    def test_bad_shape_and_mismatched_companion_are_rejected(self):
        for shape in ((1, 1, 32, 192, 128, 3), (4, 1, 32, 192, 128, 3),
                      (2, 1, 32, 160, 128, 3), (3, 3, 32, 192, 128, 3),
                      (3, 1, 31, 192, 128, 3), (3, 1, 32, 128, 128, 3),
                      (3, 1, 32, 131136, 128, 3), (3, 1, 32, 192, 129, 3),
                      (3, 1, 32, 192, 16448, 3), (3, 1, 32, 192, 128, 9)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "invalid wide FC"):
                wide.spans(shape)
        for shape in ((0, 28, 9), (48, 28, 9), (43712, 28, 9), (64, 0, 9),
                      (64, 33, 9), (64, 28, 3)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "invalid wide reduction"):
                wide.output(shape)

        (step,), caps, _, _ = lowered_fixture((0, 2048, 28, (256,)))
        self.assertRaisesRegex(ValueError, "wide contract", wide.transform, (step,), caps, 3)
        (decode,), decode_caps, _, _ = lowered_fixture((0, 2048, 1, (256,)))
        self.assertRaisesRegex(ValueError, "no eligible", wide.transform, (decode,), decode_caps, 9)
        product, = launches(step, matrix.FC)
        index = step.commands.index(product)
        separated = replace(step, commands=(*step.commands[:index + 1], Wait(0), *step.commands[index + 1:]))
        self.assertRaisesRegex(ValueError, "expected matching sum", wide.transform, (separated,), caps, 9)
        p1 = launches(step, matrix.SIX)[0].arguments[1]
        bad_product_order = modify(step, matrix.SIX, {0: lambda _: p1})
        bad_logical_m = modify(step, matrix.SIX, {7: lambda size: size - 1})
        for bad in (bad_product_order, bad_logical_m):
            with self.assertRaisesRegex(ValueError, "bad product layout"):
                wide.transform((bad,), caps, 9)

    def test_two_weight_planes_keep_three_activation_submissions(self):
        (step,), caps, _, _ = lowered_fixture((0, 128, 28, (96,)))
        (parent,), caps = wide.transform((step,), caps, 9)
        original, = launches(parent, wide.PRODUCT)
        activation, unit, weight, output = original.arguments[:4]
        geometry = (2, 1, 32, 192, 128, 3)
        expected = (3 * 32 * 128, 128, 2 * 96 * 128, 3 * (64 + 4 * 32 * 192))
        self.assertEqual(wide.spans(geometry), expected)
        compact = replace(original, arguments=(activation, unit, replace(weight, size=expected[2]),
                                               replace(output, size=expected[3]), *geometry))
        check_launch(compact, wide.PRODUCT, caps)
        for slot in (2, 3):
            short = list(compact.arguments)
            short[slot] = replace(short[slot], size=expected[slot] - 1)
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, "kernel access exceeds admitted view"):
                check_launch(replace(compact, arguments=tuple(short)), wide.PRODUCT, caps)


MOCK_WIDE = r"""
#include "matrix_c.h"
#include "triple_c.h"
#include <stdbool.h>
#include <xpu/runtime.h>
#include <stdint.h>
#include <stdlib.h>

struct submit {
    uintptr_t ptr[16];
    uint32_t m, n, k, terms;
};
struct matrix_context { void *stream; int owner; };
static struct submit recorded[3];
static unsigned opens, releases, calls, fail_at;

void wide_test_fail_at(unsigned index) { fail_at = index; calls = 0; }
unsigned wide_test_count(unsigned index) {
    const unsigned values[] = {opens, releases, calls};
    return values[index];
}
uintptr_t wide_test_argument(unsigned call, unsigned index) {
    return recorded[call].ptr[index];
}
uint32_t wide_test_shape(unsigned call, unsigned index) {
    const struct submit *s = &recorded[call];
    const uint32_t values[] = {s->m, s->n, s->k, s->terms};
    return values[index];
}
int kl1m_open(void *stream, void **context) {
    struct matrix_context *ctx = malloc(sizeof *ctx);
    if (!ctx) return -8;
    ctx->stream = stream;
    if (xpu_current_device(&ctx->owner)) {
        free(ctx);
        return -6;
    }
    *context = ctx;
    ++opens;
    return 0;
}
int kl1m_destroy(void *context) {
    free(context);
    ++releases;
    return 0;
}
int kl1m_run(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
             uint32_t terms, void *const ptrs[16]) {
    const struct matrix_context *ctx = context;
    int owner = -1;
    if (!ctx || ctx->stream != stream || xpu_current_device(&owner) || ctx->owner != owner)
        return 901;
    if (calls >= 3) return 902;
    struct submit *next = &recorded[calls++];
    *next = (struct submit){.m = m, .n = n, .k = k, .terms = terms};
    for (unsigned i = 0; i < 16; ++i) next->ptr[i] = (uintptr_t)ptrs[i];
    return calls == fail_at ? 920 + (int)calls : 0;
}
int kl1m_run6(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
              void *const ptrs[24]) {
    (void)context; (void)stream; (void)m; (void)n; (void)k; (void)ptrs;
    return 903;
}
"""


@unittest.skipUnless(os.environ.get("K2RT_MATRIX_TEST_XRE_HEADERS") and os.environ.get("K2RT_MATRIX_TEST_RUST"),
                     "set K2RT_MATRIX_TEST_XRE_HEADERS and K2RT_MATRIX_TEST_RUST for the CPU provider fixture")
class WideProvider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        directory = Path(temp.name)
        source = Path(__file__).resolve().parents[2]
        backend = source / "backends" / "kl1"
        mock = directory / "wide_fixture.c"
        mock.write_text(MOCK_WIDE, encoding="utf-8")
        cls.fixture = directory / "libwide-fixture.so"
        shutil.copyfile(os.environ["K2RT_MATRIX_TEST_RUST"], directory / "libk2rt.so")
        # Keep this fixture's mock XRE calls local when matrix tests load another XRE.
        subprocess.run([
            "cc", "-std=c11", "-shared", "-fPIC", "-pthread", "-Wall", "-Wextra", "-Werror",
            "-DK2RT_ENABLE_XDNN_MATRIX=1", "-I" + os.environ["K2RT_MATRIX_TEST_XRE_HEADERS"],
            "-I" + str(source / "include"), "-I" + str(source / "tensor" / "kl1_matrix"),
            str(backend / "v04" / "provider.c"), str(backend / "v03" / "archived_owner.c"),
            str(backend / "v04" / "host_xre.c"), str(mock), "-L" + str(directory), "-lk2rt",
            "-l:libcrypto.so.3", "-ldl", "-Wl,-Bsymbolic-functions,-z,defs,-z,now", "-Wl,-rpath,$ORIGIN",
            "-o", str(cls.fixture),
        ], check=True)
        cls.xre = c.CDLL(str(cls.fixture))
        cls.xre.mock_count.argtypes, cls.xre.mock_count.restype = (c.c_uint,), c.c_uint
        cls.xre.mock_fault.argtypes, cls.xre.mock_fault.restype = (c.c_int,), None

    def setUp(self):
        from examples.kl1_v04.native import Arg, Native

        self.Arg = Arg
        self.native = Native(self.fixture)
        mock = self.native.lib
        mock.wide_test_fail_at.argtypes, mock.wide_test_fail_at.restype = (c.c_uint,), None
        mock.wide_test_count.argtypes, mock.wide_test_count.restype = (c.c_uint,), c.c_uint
        mock.wide_test_argument.argtypes, mock.wide_test_argument.restype = (c.c_uint,) * 2, c.c_size_t
        mock.wide_test_shape.argtypes, mock.wide_test_shape.restype = (c.c_uint,) * 2, c.c_uint32
        self.mock = mock
        resident = os.environ.pop("K2RT_V04_RESIDENT_IMAGES", None)
        if resident is not None:
            self.addCleanup(os.environ.__setitem__, "K2RT_V04_RESIDENT_IMAGES", resident)
        self.native.open([dict(pd=pd, ordinal=pd, generation=200 + pd, pci=0x100, model=0) for pd in (0, 1)])
        self.addCleanup(self.drain_and_close)
        self.mock.wide_test_fail_at(0)

    def drain_and_close(self):
        self.xre.mock_fault(0)
        if self.native.session:
            for pd in (0, 1):
                self.native.functions["wait"](self.native.session, pd)
            self.native.close()

    def allocate(self, pd, n=768, k=128, weight_planes=3):
        sizes = (3 * 32 * k, 128, n * k, 192 + 3 * 32 * n * 4)
        args = []
        for slot, size in enumerate(sizes):
            self.native.allocate(pd, slot, size + 128)
            args.append(self.Arg(self.native.buffers[pd, slot], 64, size, 1, 0))
        return args + [self.Arg(value, 0, 0, 2, 0) for value in (weight_planes, 1, 32, n, k, 3)]

    def call(self, args, validate=1, pd=0):
        array = (self.Arg * len(args))(*args)
        return self.native.functions["matrix"](self.native.session, pd, array, len(array), validate)

    def test_joined_rows_native_boundary(self):
        args = self.allocate(0)
        args[6].value = 96
        args[9].value = 1
        self.assertEqual(self.call(args), -1)
        args[3].offset += 128
        args[3].bytes -= 128
        self.assertEqual(self.call(args), 0)
        self.assertEqual(self.call(args, 0), 0)
        self.assertEqual(self.mock.wide_test_count(2), 1)
        self.assertEqual([self.mock.wide_test_shape(0, i) for i in range(4)], [96,768,128,1])
        self.assertEqual(self.mock.wide_test_argument(0,8), self.mock.wide_test_argument(0,12)+64)
        self.native.call("wait", self.native.session, 0)
        self.assertEqual(self.native.close(), 0)

    def test_success_submits_three_exact_single_term_layouts(self):
        self.verify_success(768, 3)

    def test_two_weight_planes_use_their_own_width_alignment(self):
        self.verify_success(832, 2)

    def verify_success(self, n, weight_planes):
        pd, k = 1, 128
        args = self.allocate(pd, n, k, weight_planes)
        opens, releases = (self.mock.wide_test_count(i) for i in (0, 1))
        self.assertEqual(self.call(args, 0, pd), -1)
        self.assertEqual(self.call(args, 1, pd), 0)
        self.assertEqual(self.call(args, 1, pd), 0)
        self.assertEqual(self.mock.wide_test_count(0), opens + 1)
        self.assertEqual(self.mock.wide_test_count(2), 0)
        self.assertEqual(self.call(args, 0, pd), 0)
        self.assertEqual(self.mock.wide_test_count(2), 3)
        base = [self.mock.wide_test_argument(0, i) for i in range(16)]
        for plane in range(3):
            actual = [self.mock.wide_test_argument(plane, i) for i in range(16)]
            expected = [0] * 16
            expected[0] = base[0] + plane * 32 * k
            expected[2] = base[2]
            expected[4] = base[4]
            expected[6] = base[2] + 64
            expected[8] = base[12] + 192 + plane * 32 * n * 4
            expected[12] = base[12] + plane * 64
            self.assertTrue(all(actual[i] and actual[i] % 64 == 0 for i in (0, 2, 4, 6, 8, 12)))
            self.assertEqual(actual, expected)
            self.assertEqual([self.mock.wide_test_shape(plane, i) for i in range(4)], [32, n, k, 1])
        report = self.native.report()
        self.assertEqual((report["pending_mask"], report["ambiguous_mask"], report["launch_attempts"],
                          report["launches"]), (2, 0, 3, 3))
        self.assertEqual(self.call(args, 1, pd), -3)
        self.native.call("wait", self.native.session, pd)
        self.assertEqual(self.native.close(), 0)
        self.assertEqual(self.mock.wide_test_count(1), releases + 1)

    def test_bad_native_shape_pointer_and_scalar_metadata_admit_no_work(self):
        args = self.allocate(0)
        opens = self.mock.wide_test_count(0)
        self.assertEqual(self.call(args[:7]), -1)
        self.assertEqual(self.call(args, validate=2), -1)
        self.assertEqual(self.call(args, pd=1), -1)
        self.assertEqual(self.call(args, pd=2), -4)
        for index, value in ((4, 0), (4, 1), (4, 4), (5, 0), (5, 3), (6, 31), (7, 0), (7, 64), (7, 131136),
                             (8, 0), (8, 129), (8, 16448), (9, 6), (9, 9), (9, 1 << 32)):
            changed = args.copy()
            changed[index] = self.Arg(value, 0, 0, 2, 0)
            with self.subTest(index=index, value=value):
                self.assertEqual(self.call(changed), -1)
        for index, value in ((4, self.Arg(3, 64, 0, 2, 0)), (5, self.Arg(1, 0, 64, 2, 0)),
                             (6, self.Arg(32, 0, 0, 3, 0)), (7, self.Arg(768, 0, 0, 2, 1)),
                             (1, self.Arg(args[1].value, 64, 64, 1, 0)),
                             (1, self.Arg(args[0].value, 64, 128, 1, 0)),
                             (2, self.Arg(args[2].value, 192, args[2].bytes, 1, 0)),
                             (3, self.Arg(args[3].value, 64, args[3].bytes - 64, 1, 0))):
            changed = args.copy()
            changed[index] = value
            with self.subTest(index=index, value=value.value):
                self.assertEqual(self.call(changed), -1)
        changed = args.copy()
        changed[1] = self.Arg(args[1].value, 65, 128, 1, 0)
        self.assertEqual(self.call(changed), -9)
        self.assertEqual(self.mock.wide_test_count(0), opens)
        self.assertEqual(self.mock.wide_test_count(2), 0)
        report = self.native.report()
        self.assertEqual((report["failed"], report["pending_mask"], report["launch_attempts"]), (0, 0, 0))
        self.assertEqual(self.native.close(), 0)

    def verify_partial_submit(self, fail_at, pd):
        args = self.allocate(pd)
        releases, frees = self.mock.wide_test_count(1), self.xre.mock_count(1)
        streams_destroyed = self.xre.mock_count(2)
        self.assertEqual(self.call(args, 1, pd), 0)
        self.mock.wide_test_fail_at(fail_at)
        self.assertEqual(self.call(args, 0, pd), -6)
        report = self.native.report()
        self.assertEqual(self.mock.wide_test_count(2), fail_at)
        self.assertEqual((report["failed"], report["pd"], report["operation"], report["status"], report["sdk"]),
                         (1, pd, 9, -6, 920 + fail_at))
        self.assertEqual((report["pending_mask"], report["ambiguous_mask"], report["launch_attempts"],
                          report["launches"]), (1 << pd, 1 << pd, 3, 0))
        self.assertEqual(self.call(args, 0, pd), -5)
        self.assertEqual(self.mock.wide_test_count(2), fail_at)
        self.xre.mock_fault(6)  # The explicit stream's wait also fails.
        self.assertEqual(self.native.functions["wait"](self.native.session, pd), -6)
        self.assertEqual(self.native.close(), -3)
        self.assertEqual(self.mock.wide_test_count(1), releases)
        self.assertEqual(self.xre.mock_count(1), frees)
        self.assertEqual(self.xre.mock_count(2), streams_destroyed + 1)  # Only the idle peer closes.
        report = self.native.report()
        self.assertEqual((report["pending_mask"], report["ambiguous_mask"], report["sdk"]),
                         (1 << pd, 1 << pd, 920 + fail_at))
        self.xre.mock_fault(0)
        self.native.call("wait", self.native.session, pd)
        report = self.native.report()
        self.assertEqual((report["pending_mask"], report["ambiguous_mask"], report["failed"]), (0, 0, 1))
        self.assertEqual(self.native.close(), 0)
        self.assertEqual(self.mock.wide_test_count(1), releases + 1)
        self.assertEqual(self.xre.mock_count(1), frees + 4)
        self.assertEqual(self.xre.mock_count(2), streams_destroyed + 2)

    def test_first_submit_failure(self):
        self.verify_partial_submit(1, 0)

    def test_second_submit_failure(self):
        self.verify_partial_submit(2, 1)

    def test_third_submit_failure(self):
        self.verify_partial_submit(3, 0)


if __name__ == "__main__":
    unittest.main()
