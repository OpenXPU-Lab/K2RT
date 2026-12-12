"""Host-only contract guards for matrix lowering, folded output and ownership."""

import ctypes as c
from dataclasses import dataclass, replace
import importlib.util
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from . import fold, matrix, q8_simd_v2
from .commands import Copy, Launch, View, Wait, overlaps
from .q8_panel import Packing, PanelShape


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


@dataclass(frozen=True)
class Weight:
    view: View


def graph(n=64, k=6144, rows=1, pitch=None):
    if pitch is None:
        pitch = n
    packed = PanelShape(n, k)
    w = View(0, 0, 0, packed.bytes)
    x = View(0, 1, 0, rows * k * 4)
    y = View(0, 2, 64, ((rows - 1) * pitch + n) * 4)
    kernel = q8_simd_v2.KERNELS[rows != 1]
    command = Launch(0, kernel, (w, x, y, n, k, rows, pitch))
    caps = {(0, 0): w.size, (0, 1): x.size + 512, (0, 2): y.offset + y.size + 512}
    return Step((command, Wait(0)), {(0, "result"): y}), caps, (Weight(w),), (Packing(w, w, packed),)


def compile_fixture(step, caps, weights, packing, terms=6):
    return matrix.compile_matrix((step,), caps, weights, packing, q8_simd_v2.KERNELS, terms)


class CompilerMatrixContract(unittest.TestCase):
    def test_shape_contract_and_same_domain_alias(self):
        for options in ({"n": 63}, {"k": 16385}, {"rows": 33}, {"pitch": 32}, {"rows": 2, "pitch": 80}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                compile_fixture(*graph(**options))
        step, caps, weights, packing = graph()
        launch = step.commands[0]
        for unsafe_output in (replace(launch.arguments[1], size=launch.arguments[2].size),
                              replace(launch.arguments[2], owner=1)):
            mutated = replace(launch, arguments=(*launch.arguments[:2], unsafe_output, *launch.arguments[3:]))
            with self.subTest(unsafe_output=unsafe_output), self.assertRaises(ValueError):
                compile_fixture(replace(step, commands=(mutated, *step.commands[1:])), caps, weights, packing)

    def test_one_term_weight_elements_fit_the_sdk_index_type(self):
        # Each axis fits independently and the byte allocation fits one aperture.
        # Their product is one element beyond the signed SDK index contract.
        with self.assertRaises(ValueError):
            compile_fixture(*graph(n=131072, k=16384), terms=1)

    def test_copy_cannot_overflow_the_destination_logical_view(self):
        step, caps, weights, packing = graph()
        transfer = Copy(View(0, 1, 64, 256), View(1, 1, 0, 64))
        caps[1, 1] = 4096  # The allocation fits the write. The declared view does not.
        with self.assertRaises(ValueError):
            compile_fixture(replace(step, commands=(transfer, *step.commands)), caps, weights, packing)

    def test_matrix_scratch_does_not_admit_an_unplanned_input_or_output(self):
        step, caps, weights, packing = graph()
        launch = step.commands[0]
        unallocated = max(slot for _, slot in caps) + 1
        for index in (1, 2):
            arguments = list(launch.arguments)
            arguments[index] = replace(arguments[index], allocation=unallocated)
            changed = replace(step, commands=(replace(launch, arguments=tuple(arguments)), *step.commands[1:]))
            with self.subTest(index=index), self.assertRaises(ValueError):
                compile_fixture(changed, caps, weights, packing)

    def test_copy_does_not_cross_unfinished_compute(self):
        step, caps, weights, packing = graph()
        transfer = Copy(View(0, 1, 64, 64), View(1, 1, 0, 64))
        caps[1, 1] = 4096
        placed = replace(step, commands=(step.commands[0], transfer, step.commands[1]))
        try:
            lowered, _, _, _ = compile_fixture(placed, caps, weights, packing)
        except ValueError:
            return
        pending = set()
        for command in lowered[0].commands:
            if isinstance(command, Launch):
                pending.add(command.owner)
            elif isinstance(command, Wait):
                pending.remove(command.owner)
            elif isinstance(command, Copy):
                self.assertTrue(pending.isdisjoint((command.source.owner, command.destination.owner)))

    def test_fold_rejects_incorrect_partial_layout(self):
        (step,), caps, _, _ = compile_fixture(*graph())
        commands = list(step.commands)
        reduce_index = next(i for i, command in enumerate(commands) if isinstance(command, Launch) and command.kernel == matrix.SIX)
        actual = commands[reduce_index]
        commands[reduce_index] = replace(actual, arguments=(actual.arguments[1], *actual.arguments[1:]))
        with self.assertRaises(ValueError):
            fold.transform((replace(step, commands=tuple(commands)),), caps)

    def test_fold_cannot_overwrite_an_adjacent_live_view(self):
        (step,), caps, _, _ = compile_fixture(*graph())
        fc = next(command for command in step.commands if isinstance(command, Launch) and command.kernel == matrix.FC)
        products = fc.arguments[3]
        adjacent = replace(products, offset=products.offset + products.size, size=64)
        new_caps = caps | {(adjacent.owner, adjacent.allocation): adjacent.offset + adjacent.size}
        occupied = replace(step, io=step.io | {(0, "independent-output"): adjacent})
        try:
            altered, _ = fold.transform((occupied,), new_caps)
        except ValueError:
            return
        packet = next(command for command in altered[0].commands if isinstance(command, Launch) and command.kernel == fold.PRODUCT)
        self.assertFalse(overlaps(packet.arguments[3], adjacent))

    def test_fold_cannot_admit_a_reconstruction_output_in_its_fresh_scratch(self):
        (step,), caps, _, _ = compile_fixture(*graph())
        commands = list(step.commands)
        pos = next(i for i, command in enumerate(commands) if isinstance(command, Launch) and command.kernel == matrix.SIX)
        original = commands[pos]
        scratch = 1 + max(slot for _, slot in caps)
        unplanned = replace(original.arguments[-2], allocation=scratch)
        commands[pos] = replace(original, arguments=(*original.arguments[:-2], unplanned, original.arguments[-1]))
        with self.assertRaises(ValueError):
            fold.transform((replace(step, commands=tuple(commands)),), caps)

    def test_fold_diagonal_span_and_overflow(self):
        (step,), caps, _, _ = compile_fixture(*graph(rows=2))
        (folded,), new_caps = fold.transform((step,), caps)
        product = next(node for node in folded.commands if isinstance(node, Launch) and node.kernel == fold.PRODUCT)
        reduce = next(node for node in folded.commands if isinstance(node, Launch) and node.kernel == fold.DIAGONAL)
        self.assertEqual(product.arguments[4:], (3, 32, 64, 6144, 6))
        self.assertEqual(reduce.arguments[-2], step.io[0, "result"])
        geometry, = reduce.arguments[-1:]
        partials, physical_width = 6, 64 * 3
        required = 2 * 3 * physical_width * 4
        self.assertEqual(fold.spans((geometry,)), (required,) * partials + (2 * 64 * 4,))
        # Last gather covers the final admitted physical lane exactly.
        for row in range(2):
            for lane in range(3):
                start = (row * 3 + lane) * physical_width
                self.assertLessEqual((start + physical_width) * 4, required)
        self.assertLess(new_caps[product.arguments[3].owner, product.arguments[3].allocation], 2**32)

        nodes = list(step.commands)
        pos = next(i for i, node in enumerate(nodes) if isinstance(node, Launch) and node.kernel == matrix.FC)
        original = nodes[pos]
        output = original.arguments[3]
        overflow = replace(output, offset=((1 << 32) - 64 - output.size) & -64)
        delta = overflow.offset - output.offset
        nodes[pos] = replace(original, arguments=(*original.arguments[:3], overflow, *original.arguments[4:]))
        reduction = nodes[pos + 1]
        nodes[pos + 1] = replace(reduction, arguments=(*(replace(v, offset=v.offset + delta) for v in reduction.arguments[:6]),
                                                         *reduction.arguments[6:]))
        near_limit = caps | {(overflow.owner, overflow.allocation): overflow.offset + overflow.size}
        try:
            (relocated,), expanded = fold.transform((replace(step, commands=tuple(nodes)),), near_limit)
        except ValueError:
            return
        new_output = next(node.arguments[3] for node in relocated.commands if isinstance(node, Launch) and node.kernel == fold.PRODUCT)
        self.assertNotEqual(new_output.allocation, overflow.allocation)
        self.assertEqual(expanded[overflow.owner, overflow.allocation], near_limit[overflow.owner, overflow.allocation])
        self.assertLessEqual(new_output.offset + new_output.size, (1 << 32) - 64)

    def test_library_scale_slots_do_not_overlap_activation_scratch_of_other_widths(self):
        from examples.kl1_v04.matrix_codec import workspaces

        short, small_caps, first_weights, first_pack = graph(k=2048)
        wide, large_caps, second_weights, second_pack = graph(k=6144)
        old = second_weights[0].view
        relocated = replace(old, offset=(first_weights[0].view.size + 63) & -64)
        wide_op = wide.commands[0]
        wide = replace(wide, commands=(replace(wide_op, arguments=(relocated, *wide_op.arguments[1:])), *wide.commands[1:]))
        capacities = small_caps | large_caps | {(relocated.owner, relocated.allocation): relocated.offset + relocated.size}
        compiled, _, _, _ = matrix.compile_matrix((short, wide), capacities, (*first_weights, Weight(relocated)),
                                                   (*first_pack, Packing(relocated, relocated, second_pack[0].shape)),
                                                   q8_simd_v2.KERNELS, 6)
        output_scales = workspaces(tuple(s.commands for s in compiled))
        auxiliaries = []
        for step in compiled:
            for command in step.commands:
                if isinstance(command, Launch) and command.kernel == matrix.SCAN:
                    auxiliaries.append(command.arguments[1])
                if isinstance(command, Launch) and command.kernel == matrix.TRIPLE:
                    auxiliaries.extend(command.arguments[2:5])
        self.assertTrue(output_scales and auxiliaries)
        self.assertFalse(any(overlaps(scale, activation) for scale in output_scales for activation in auxiliaries))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy for host status decoding")
class StatusMatrixContract(unittest.TestCase):
    def test_each_six_term_scale_slot_is_checked(self):
        from examples.kl1_v04.matrix_codec import check_status

        class Readback:
            def __init__(self, blob):
                self.blob = blob

            def download(self, _):
                return self.blob

        view = View(0, 0, 0, 256)
        valid = list((0x3f800000,) * 48 + (0,) * 16)
        self.assertEqual(check_status(Readback(struct.pack("<64I", *valid)), (view,), 6), 256)
        for index, value in ((32, 0), (32, 0x7fc00000), (16, 0xff800000), (47, 0x3f000000)):
            with self.subTest(index=index, value=value):
                malformed = valid.copy()
                malformed[index] = value
                with self.assertRaises(ArithmeticError):
                    check_status(Readback(struct.pack("<64I", *malformed)), (view,), 6)


MOCK_MATRIX = r"""
#include "matrix_c.h"
#include "triple_c.h"
#include <stdlib.h>

static int injected;
static unsigned opens, releases, launches, actual_n, actual_k;
void matrix_test_inject(int value) { injected = value; }
unsigned matrix_test_count(unsigned index) {
    const unsigned values[] = {opens, releases, launches, actual_n, actual_k};
    return index < sizeof values / sizeof *values ? values[index] : 0;
}

int kl1m_open(void *stream, void **context) {
    ++opens;
    if (injected == 1) return -7;
    void **handle = malloc(sizeof *handle);
    if (!handle) return -8;
    *handle = stream;
    *context = handle;
    return 0;
}
int kl1m_destroy(void *context) {
    ++releases;
    free(context);
    return injected == 3 ? -7 : 0;
}
int kl1m_run(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
             uint32_t terms, void *const ptrs[16]) {
    ++launches;
    actual_n = n;
    actual_k = k;
    if (!context || *(void **)context != stream || m != 32 || !terms || !ptrs[0]) return -4;
    return injected == 2 ? -6 : 0;
}
int kl1m_run6(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k, void *const ptrs[24]) {
    return kl1m_run(context, stream, m, n, k, 6, ptrs);
}
"""


def build_mock_provider(directory, include, rust):
    source = Path(__file__).resolve().parents[2]
    backend = source / "backends" / "kl1"
    mock = directory / "matrix_fixture.c"
    mock.write_text(MOCK_MATRIX, encoding="utf-8")
    library = directory / "libmatrix-fixture.so"
    xre = directory / "libxpurt.so.1"
    shutil.copyfile(rust, directory / "libk2rt.so")
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-I" + str(include), str(backend / "v04" / "host_xre.c"),
                    "-Wl,-soname,libxpurt.so.1", "-o", str(xre)], check=True)
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-pthread", "-Wall", "-Wextra", "-Werror",
                    "-DK2RT_ENABLE_XDNN_MATRIX=1", "-I" + str(include), "-I" + str(source / "include"),
                    "-I" + str(source / "tensor" / "kl1_matrix"), str(backend / "v04" / "provider.c"),
                    str(backend / "v03" / "archived_owner.c"), str(mock), "-L" + str(directory), "-lk2rt",
                    "-l:libxpurt.so.1", "-l:libcrypto.so.3", "-ldl", "-Wl,-z,defs,-z,now", "-Wl,-rpath,$ORIGIN",
                    "-o", str(library)], check=True)
    return library, xre


@unittest.skipUnless(os.environ.get("K2RT_MATRIX_TEST_XRE_HEADERS") and os.environ.get("K2RT_MATRIX_TEST_RUST"),
                     "set K2RT_MATRIX_TEST_XRE_HEADERS and K2RT_MATRIX_TEST_RUST for the CPU provider fixture")
class NativeMatrixContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.fixture, xre = build_mock_provider(Path(cls.temp.name), Path(os.environ["K2RT_MATRIX_TEST_XRE_HEADERS"]),
                                               Path(os.environ["K2RT_MATRIX_TEST_RUST"]))
        cls.xre = c.CDLL(str(xre))
        cls.xre.mock_count.argtypes, cls.xre.mock_count.restype = (c.c_uint,), c.c_uint
        cls.xre.mock_fault.argtypes, cls.xre.mock_fault.restype = (c.c_int,), None

    def setUp(self):
        from examples.kl1_v04.native import Arg, Native

        self.Arg = Arg
        self.native = Native(self.fixture)
        self.native.lib.matrix_test_inject.argtypes, self.native.lib.matrix_test_inject.restype = (c.c_int,), None
        self.native.lib.matrix_test_count.argtypes, self.native.lib.matrix_test_count.restype = (c.c_uint,), c.c_uint
        resident = os.environ.pop("K2RT_V04_RESIDENT_IMAGES", None)
        if resident is not None:
            self.addCleanup(os.environ.__setitem__, "K2RT_V04_RESIDENT_IMAGES", resident)
        self.addCleanup(self.native.lib.matrix_test_inject, 0)
        self.addCleanup(self.xre.mock_fault, 0)
        self.native.lib.matrix_test_inject(0)
        self.xre.mock_fault(0)
        self.native.open([dict(pd=pd, ordinal=pd, generation=100 + pd, pci=0x100, model=0) for pd in (0, 1)])

    def allocate(self, f=1, n=64, k=128, terms=6):
        planes = 3 if terms == 6 else (2 if terms > 1 else 1)
        sizes = (32 * k * planes, 64 * planes, (n * k + 64) * planes, (32 * n * f * 4 + 64) * terms)
        args = []
        for slot, size in enumerate(sizes):
            self.native.allocate(0, slot, size)
            args.append(self.Arg(self.native.buffers[0, slot], 0, size, 1, 0))
        shape = (32, n, k, terms) if f == 1 else (f, 32, n, k, terms)
        return args + [self.Arg(value, 0, 0, 2, 0) for value in shape]

    def call(self, args, validate=1, pd=0):
        values = (self.Arg * len(args))(*args)
        return self.native.functions["matrix"](self.native.session, pd, values, len(values), validate)

    def test_shape_overflow_cross_domain_and_same_buffer_alias(self):
        args = self.allocate()
        opens = self.native.lib.matrix_test_count(0)
        self.assertEqual(self.call(args, validate=2), -1)
        self.assertEqual(self.call(args, pd=1), -1)
        for index, invalid in ((4, 0), (5, 0xffffffff), (5, 65), (6, 16385), (7, 2)):
            with self.subTest(index=index, invalid=invalid):
                modified = args.copy()
                modified[index] = self.Arg(invalid, 0, 0, 2, 0)
                self.assertEqual(self.call(modified), -1)
        modified = args.copy()
        modified[1] = self.Arg(args[0].value, 64, args[1].bytes, 1, 0)
        self.assertEqual(self.call(modified), -1)
        for factor in (0, 1, 9):
            self.assertEqual(self.call([*args[:4], self.Arg(factor, 0, 0, 2, 0), *args[4:]]), -1)
        self.assertEqual(self.native.lib.matrix_test_count(0), opens)
        self.assertEqual(self.native.close(), 0)

    def test_fold_passes_physical_dimension_and_drains_before_destroy(self):
        args = self.allocate(f=2)
        releases = self.native.lib.matrix_test_count(1)
        self.assertEqual(self.call(args), 0)
        self.assertEqual(self.call(args, validate=0), 0)
        self.assertEqual((self.native.lib.matrix_test_count(3), self.native.lib.matrix_test_count(4)), (128, 64))
        self.assertEqual(self.native.report()["pending_mask"], 1)
        self.assertEqual(self.call(args), -3)
        self.assertEqual(self.native.close(), -3)
        self.assertEqual(self.native.lib.matrix_test_count(1), releases)
        self.native.call("wait", self.native.session, 0)
        self.assertEqual(self.native.close(), 0)
        self.assertEqual(self.native.lib.matrix_test_count(1), releases + 1)

    def test_ambiguous_matrix_submit_and_wait_keep_resources_pinned_until_drain(self):
        args = self.allocate()
        releases = self.native.lib.matrix_test_count(1)
        self.assertEqual(self.call(args), 0)
        self.native.lib.matrix_test_inject(2)
        self.assertEqual(self.call(args, validate=0), -6)
        report = self.native.report()
        self.assertEqual((report["pending_mask"], report["ambiguous_mask"], report["launch_attempts"], report["launches"]), (1, 1, 6, 0))
        self.xre.mock_fault(6)
        self.assertEqual(self.native.functions["wait"](self.native.session, 0), -6)
        self.assertEqual(self.native.close(), -3)
        self.assertEqual(self.native.lib.matrix_test_count(1), releases)
        self.xre.mock_fault(0)
        self.native.call("wait", self.native.session, 0)
        self.assertEqual(self.native.close(), 0)
        self.assertEqual(self.native.lib.matrix_test_count(1), releases + 1)

    def test_ambiguous_context_initialization_retains_its_domain(self):
        args = self.allocate()
        destroyed = self.xre.mock_count(2)
        self.native.lib.matrix_test_inject(1)
        self.assertNotEqual(self.call(args), 0)
        report = self.native.report()
        self.assertEqual(report["release_status"], -7)
        self.assertEqual(report["pinned_mask"] & 1, 1)
        self.assertEqual(self.native.close(), -3)
        self.assertEqual(self.xre.mock_count(2), destroyed + 1)  # The clean peer may close.

    def test_failed_context_destroy_is_not_retried_or_followed_by_buffer_free(self):
        args = self.allocate()
        destroyed = self.xre.mock_count(2)
        freed = self.xre.mock_count(1)
        releases = self.native.lib.matrix_test_count(1)
        self.assertEqual(self.call(args), 0)
        self.native.lib.matrix_test_inject(3)
        self.assertEqual(self.native.close(), -7)
        self.assertEqual(self.native.report()["pinned_mask"] & 1, 1)
        self.assertEqual(self.native.close(), -3)
        self.assertEqual(self.native.lib.matrix_test_count(1), releases + 1)
        self.assertEqual(self.xre.mock_count(1), freed)
        self.assertEqual(self.xre.mock_count(2), destroyed + 1)  # Peer stream is independent.


if __name__ == "__main__":
    unittest.main()
