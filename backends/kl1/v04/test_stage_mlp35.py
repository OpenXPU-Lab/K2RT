# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for the separately staged MLP provider."""

import ctypes
from pathlib import Path
import runpy
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch

from backends.kl1.v04.stage_mlp35 import ABI, BACKEND, PUBLIC, sources, stage
from runtime.native import GraphCommand, Native


class StageMlp35Test(TestCase):
    def test_staged_runtime_can_load_its_own_command_ir(self):
        self.assertFalse(any("examples/" in name for name in sources()))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "provider"
            stage(destination)
            root = (destination / "src").resolve()
            clean = [v for v in sys.path if v and Path(v).resolve()!=PUBLIC]
            with patch.dict(sys.modules),patch.object(sys,"path",[str(root),*clean]):
                for name in tuple(sys.modules):
                    if name.split(".")[0] in {"compiler","runtime"}:
                        del sys.modules[name]
                from runtime import native
                from compiler.ir import commands
                from compiler.v04 import matrix, stacked, fold, wide
                self.assertIs(native.Launch,commands.Launch)
                self.assertEqual(native.Native.arg_slots,17)
                self.assertEqual(commands.compile_commands((),(),{},frozenset()),((),()))
                for mod in (native,commands,matrix,stacked,fold,wide,sys.modules["compiler.registry"]):
                    self.assertTrue(Path(mod.__file__).is_relative_to(root))

    def test_sources_keep_aperture_and_default_provider_unchanged(self):
        prefix = "src/" + BACKEND
        files = sources()
        aperture = (PUBLIC / BACKEND / "aperture_probe.c").read_bytes()
        self.assertEqual(files[prefix + "aperture_probe.c"], aperture)
        self.assertIn(b'#include "provider.c"', aperture)
        checked = files[prefix + "check-sdk.sh"]
        self.assertIn(b"K2RT_ENABLE_SDNN_BIND=1\nK2RT_ENABLE_TIER9=0\nK2RT_ENABLE_PAIR_STUDY=0", checked)
        self.assertIn(b"source_file=aperture_probe.c", checked)
        provider = files[prefix + "provider.c"]
        self.assertIn(b"sizeof(k2rt_v04_graph_command) == 600", provider)
        self.assertIn(b"if ((packed[i] & 255) || !aperture", provider)
        self.assertIn(b"return 0x4D4C5011u;", provider)
        self.assertNotIn(b"k2rt_v04_mlp35_abi", (PUBLIC / BACKEND / "provider.c").read_bytes())

        exports = files[prefix + "exports.map"]
        for symbol in (ABI, "k2rt_v04_mlp35_abi;", "k2rt_v04_probe_aperture;", "k2rt_v04_bind_sd;",
                       "k2rt_v04_graph_prepare;", "k2rt_v04_graph_cycle;"):
            self.assertIn(symbol.encode(), exports)
        for symbol in ("k2rt_study_pair;", "k2rt_v04_workspace_budget;", "k2rt_v04_workspace_alloc;"):
            self.assertNotIn(symbol.encode(), exports)

    def test_stage_requires_fresh_destination_and_python_records_match(self):
        self.assertEqual((Native.arg_slots, ctypes.sizeof(GraphCommand)), (16, 568))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "new stage"
            self.assertEqual(stage(destination), len(sources()))
            staged = runpy.run_path(str(destination / "src/runtime/native.py"))
            self.assertEqual(staged["Native"].arg_slots, 17)
            self.assertEqual(ctypes.sizeof(staged["Image"]), 56)
            self.assertEqual(ctypes.sizeof(staged["GraphCommand"]), 600)
            with self.assertRaises(FileExistsError):
                stage(destination)
        with self.assertRaisesRegex(ValueError, "outside the public checkout"):
            stage(PUBLIC / "unexpected-build-output")
