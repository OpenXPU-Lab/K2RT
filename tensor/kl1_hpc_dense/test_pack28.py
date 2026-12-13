# SPDX-License-Identifier: Apache-2.0

from io import BytesIO
from unittest import TestCase
from zipfile import ZipFile

import numpy as np

from compiler.v04.commands import View

from . import pack28
from .bench_packed import record_array


class DensePack28(TestCase):
    def test_shape_spans_and_lower(self):
        for groups in pack28.GROUPS:
            with self.subTest(groups=groups):
                source, codes, status = expected = (28 * groups * 128, groups * 4096 + 8192, 28 * (groups // 32) * 64)
                self.assertEqual(pack28.pack_spans((groups,)), expected)
                views = (View(1, 0, 0, source), View(1, 0, source, codes), View(1, 0, source+codes, status))
                bounds = {(1, 0): sum(expected)}
                command = pack28.lower(1, *views, groups, bounds)
                self.assertEqual(command.arguments, (*views, groups))
                self.assertEqual((command.kernel.cluster_count, command.kernel.core_count), (4, 16))
                with self.assertRaises(ValueError):
                    pack28.lower(1, views[0], views[0], views[2], groups, bounds)
                with self.assertRaises(ValueError):
                    pack28.lower(1, *views[:2], View(1, 0, source+codes, status-64), groups, bounds)
                with self.assertRaises(ValueError):
                    pack28.lower(0, *views, groups, bounds)
        for invalid in (32, 128, 0, -64, 64.0, True):
            with self.assertRaises(ValueError):
                pack28.pack_spans((invalid,))

    def test_capture_preserves_raw_code_and_float_bits(self):
        payloads = {"codes": (b"\x01\x80\0\xff", "|i1"),
                    "status": (b"\x00\x01\x02\x03" * 16, "<i4"),
                    "partial": (b"\xff\xff\xff\x7f", "<f4")}
        stream = BytesIO()
        with ZipFile(stream, "w") as result:
            for name, (raw, dtype) in payloads.items():
                record_array(result, name, raw, dtype)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as capture:
            for name, (raw, dtype) in payloads.items():
                self.assertEqual(capture[name].dtype, np.dtype(dtype))
                self.assertEqual(capture[name].tobytes(), raw)
