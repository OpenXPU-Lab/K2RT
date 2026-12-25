# SPDX-License-Identifier: Apache-2.0
"""Run under python -IB. Only the import smoke test uses the reviewed source tree."""
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
tool = runpy.run_path(str(Path(__file__).with_name("controller.py")))
assemble, verify, manifest = (tool[name] for name in ("assemble", "verify", "manifest"))
SOURCE = "ab"*20


class Controller(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.src = self.root/"clean source"
        self.out = self.root/"portable"
        self.trust = self.root/"trusted.json"
        for name in tool["MEMBERS"]:
            path = self.src/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"# "+name.encode()+b"\r\n")
        self.raw = manifest(self.src, SOURCE)
        self.trust.write_bytes(self.raw)
        self.pin = sha256(self.raw).hexdigest()

    def test_compatible_export_and_relocation_without_git(self):
        expected = {name:sha256(b"# "+name.encode()+b"\n").hexdigest() for name in tool["MEMBERS"]}
        self.assertEqual(len(expected), 40)
        self.assertTrue({"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"} <= expected.keys())
        self.assertEqual(self.raw, json.dumps(dict(objects=expected, source=SOURCE), sort_keys=True).encode())
        (self.src/"private.bin").write_bytes(b"excluded")
        with patch.dict(os.environ, PATH=""):
            assemble(self.src, self.out, trusted=self.trust)
            other = self.root/"moved"
            self.out.rename(other)
            verify(other, expected=self.pin)
            assemble(self.src, self.out, source=SOURCE, expected=self.pin)
            verify(self.out, trusted=self.trust)
        for name in (*expected, "sources.json"):
            self.assertEqual((other/name).read_bytes(), (self.out/name).read_bytes())
        self.assertFalse((self.out/"private.bin").exists())
        self.assertEqual((self.out/"sources.json").read_bytes(), self.raw)

    def test_no_self_approval_or_overwrite(self):
        for kwargs in ({}, dict(source=SOURCE), dict(expected=self.pin),
                       dict(expected="f"*64, source=SOURCE), dict(expected=self.pin, source="0"*40),
                       dict(trusted=self.trust, expected="bad")):
            with self.assertRaises(ValueError):
                assemble(self.src, self.out, **kwargs)
            self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            assemble(self.src, self.src/"sub", trusted=self.trust)
        assemble(self.src, self.out, trusted=self.trust)
        for kwargs in ({}, dict(trusted=self.out/"sources.json"), dict(expected="e"*64)):
            with self.assertRaises(ValueError):
                verify(self.out, **kwargs)
        for target in (self.out, self.src, self.root/"existing"):
            target.mkdir(exist_ok=True)
            with self.assertRaises((OSError, ValueError)):
                assemble(self.src, target, trusted=self.trust)
        verify(self.out, expected=self.pin)

    def test_cli_candidate_and_both_release_checks(self):
        new = self.root/"review.json"
        stream = StringIO()
        with redirect_stdout(stream):
            tool["main"](["manifest", str(self.src), SOURCE, "--out", str(new)])
            tool["main"](["assemble", str(self.src), str(self.out), "--source", SOURCE, "--sha256", self.pin])
            tool["main"](["verify", str(self.out), "--manifest", str(new), "--sha256", self.pin])
        self.assertEqual(new.read_bytes(), self.raw)
        self.assertEqual(stream.getvalue().splitlines(), [f"{SOURCE} 40 {self.pin}"]*3)

    def test_staging_failure_and_competing_empty_directory(self):
        def corrupt(stage, **kwargs):
            (stage/"NOTICE").write_bytes(b"corrupt")
            return verify(stage, **kwargs)
        with patch.dict(assemble.__globals__, verify=corrupt), self.assertRaises(ValueError):
            assemble(self.src, self.out, trusted=self.trust)
        self.assertFalse(self.out.exists())
        def compete(stage, **kwargs):
            self.out.mkdir()
            return verify(stage, **kwargs)
        with patch.dict(assemble.__globals__, verify=compete), self.assertRaises(OSError):
            assemble(self.src, self.out, trusted=self.trust)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_reparse_flag_and_hard_link(self):
        assemble(self.src, self.out, trusted=self.trust)
        original = Path.lstat
        for name in ("compiler/ir", "NOTICE"):
            def marked(path):
                info = original(path)
                if path == self.out/name:
                    return SimpleNamespace(st_mode=info.st_mode,
                        st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
                return info
            with patch.object(Path, "lstat", marked), self.assertRaisesRegex(ValueError, "link"):
                verify(self.out, expected=self.pin)
        def multiple(path):
            info = original(path)
            if path == self.out/"NOTICE":
                return SimpleNamespace(st_mode=info.st_mode, st_nlink=2)
            return info
        with patch.object(Path, "lstat", multiple), self.assertRaisesRegex(ValueError, "hard link"):
            verify(self.out, expected=self.pin)

    def test_missing_tampered_or_unlisted_files(self):
        for name in ("NOTICE", "compiler/registry.py", "runtime/kv_cache/kl1/build.sh"):
            p = self.src/name
            original = p.read_bytes()
            p.write_bytes(original+b"change")
            with self.assertRaises(ValueError):
                assemble(self.src, self.out, trusted=self.trust)
            self.assertFalse(self.out.exists())
            p.write_bytes(original)
        assemble(self.src, self.out, trusted=self.trust)
        original = (self.out/"NOTICE").read_bytes()
        (self.out/"NOTICE").write_bytes(original.replace(b"\n", b"\r\n"))
        with self.assertRaises(ValueError):
            verify(self.out, expected=self.pin)
        (self.out/"NOTICE").write_bytes(original)
        for name in ("compiler/__init__.py", "extra.pyc", "runtime/extra"):
            more = self.out/name
            more.write_bytes(b"extra")
            with self.assertRaises(ValueError):
                verify(self.out, expected=self.pin)
            more.unlink()
        (self.out/"runtime/__pycache__").mkdir()
        with self.assertRaises(ValueError):
            verify(self.out, trusted=self.trust)
        (self.out/"runtime/__pycache__").rmdir()
        (self.out/"LICENSE").rename(self.root/"withheld")
        with self.assertRaises((ValueError, OSError)):
            verify(self.out, expected=self.pin)

    def test_resigning_an_edit_does_not_update_the_independent_pin(self):
        assemble(self.src, self.out, trusted=self.trust)
        (self.out/"compiler/registry.py").write_bytes(b"changed\n")
        (self.out/"sources.json").write_bytes(manifest(self.out, SOURCE))
        for kwargs in (dict(trusted=self.trust), dict(expected=self.pin)):
            with self.assertRaises(ValueError):
                verify(self.out, **kwargs)

    def test_manifest_schema_is_closed_even_with_a_matching_digest(self):
        assemble(self.src, self.out, trusted=self.trust)
        forged = json.loads(self.raw)
        forged["objects"]["../leak"] = forged["objects"].pop("NOTICE")
        for raw in (self.raw+b"\n", self.raw.replace(b'"objects":', b'"objects": {}, "objects":'),
                    self.raw.replace(SOURCE.encode(), b"z"*40), json.dumps(forged, sort_keys=True).encode()):
            (self.out/"sources.json").write_bytes(raw)
            with self.assertRaises(ValueError):
                verify(self.out, expected=sha256(raw).hexdigest())

    @unittest.skipUnless(os.name == "posix", "real filesystem link checks on the Linux release host")
    def test_linked_member_or_parent(self):
        assemble(self.src, self.out, trusted=self.trust)
        for name in ("LICENSE", "compiler/ir"):
            original, saved = self.out/name, self.root/Path(name).name
            original.rename(saved)
            original.symlink_to(saved, target_is_directory=saved.is_dir())
            with self.assertRaises((ValueError, OSError)):
                verify(self.out, expected=self.pin)
            original.unlink()
            saved.rename(original)
        (self.root/"second").hardlink_to(self.out/"NOTICE")
        with self.assertRaisesRegex(ValueError, "hard link"):
            verify(self.out, expected=self.pin)

    def test_imports_from_the_assembled_tree_only(self):
        # Use a fresh process for this test. Do not consume modules from a
        # previously imported checkout when running a combined unittest suite.
        raw = manifest(ROOT, SOURCE)
        assemble(ROOT, self.out, source=SOURCE, expected=sha256(raw).hexdigest())
        prefixes = {"compiler", "frameworks", "runtime"}
        prefixes.update(p.stem for p in (self.out/"frameworks/ggml/model").glob("*.py"))
        with patch.dict(sys.modules), patch.object(sys, "path", [str(self.out), *sys.path]), \
                patch.object(sys, "dont_write_bytecode", True):
            for name in tuple(sys.modules):
                if name.split(".")[0] in prefixes:
                    del sys.modules[name]
            from frameworks.ggml.model import frontend
            from compiler import kl1_header63, kl1_model_routes
            from runtime.reservations.reserve import run_model
            from runtime.kl1.operators import stack_inventory
            from runtime.dense_q4 import build_stack, images
            self.assertEqual(len(images.inventory()), 384)
            self.assertIs(build_stack.images, images)
            with self.assertRaisesRegex(ValueError, "unapproved Stack build"):
                stack_inventory(b"{}", expected_sha256="0"*64)
            kl1_header63._roles_and_index(self.out)
            build_stack.sdk_pins(build_stack.RECIPE.read_bytes())
            self.assertTrue(images.PINS.is_file())
            for fn in (frontend.prepare, kl1_model_routes.bind_command, run_model, stack_inventory):
                self.assertTrue(callable(fn))
            for name, mod in tuple(sys.modules.items()):
                if name.split(".")[0] in prefixes and getattr(mod, "__file__", None):
                    self.assertIn(Path(mod.__file__).resolve().relative_to(self.out).as_posix(), tool["MEMBERS"])
        verify(self.out, expected=sha256(raw).hexdigest())

    def test_standalone_readers_share_one_verified_root(self):
        raw = manifest(ROOT, SOURCE)
        pin = sha256(raw).hexdigest()
        assemble(ROOT, self.out, source=SOURCE, expected=pin)
        verify(self.out, expected=pin)
        reader = Path("runtime/kl1/operators.py")
        driver = Path("runtime/dense_q4/build_stack.py")
        for name in (reader, driver):
            tree = ast.parse((self.out/name).read_bytes())
            self.assertFalse(any(isinstance(n,ast.ImportFrom) and n.module=="runpy" or
                                 isinstance(n,ast.Import) and any(a.name=="runpy" for a in n.names)
                                 for n in ast.walk(tree)))
        with patch.dict(sys.modules), patch.object(sys, "dont_write_bytecode", True):
            for name in tuple(sys.modules):
                if name.partition(".")[0]=="runtime":
                    del sys.modules[name]
            # Keep the other checkout reachable. Even identical source bytes
            # from there do not identify a member of the approved installation.
            with patch.object(sys,"path",[str(ROOT),*sys.path]):
                paths = list(sys.path)
                api = runpy.run_path(str(self.out/reader))
                build = runpy.run_path(str(self.out/driver))
                self.assertEqual(sys.path, paths)
                self.assertIs(api["registry_shape"],sys.modules["runtime.kl1.stack_profile"].registry_shape)
                args = [str(self.out), "common", "xre", "xdnn", "rust", "a"*64, "images", "out"]
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    build["parse"](args + ["--capture", "--qkv-tail", "queue"])
                with self.assertRaisesRegex(ValueError, "source"):
                    runpy.run_path(str(ROOT/reader))
                self.assertEqual(sys.path, paths)
        verify(self.out, expected=pin)

    def test_incompatible_cached_modules(self):
        raw = manifest(ROOT, SOURCE)
        pin = sha256(raw).hexdigest()
        assemble(ROOT, self.out, source=SOURCE, expected=pin)
        verify(self.out, expected=pin)
        # Individually preload each module from the source checkout, then
        # start the installed entry by path, as the old -IB callers do.
        for target in ("kl1.stack_profile","dense_q4.images","dense_q4.build_stack"):
            with self.subTest(target=target), patch.dict(sys.modules), \
                    patch.object(sys,"path",[str(ROOT),*sys.path]), \
                    patch.object(sys,"dont_write_bytecode",True):
                for name in tuple(sys.modules):
                    if name.partition(".")[0]=="runtime":
                        del sys.modules[name]
                if target=="kl1.stack_profile":
                    from runtime.kl1 import stack_profile as cached
                elif target=="dense_q4.images":
                    from runtime.dense_q4 import images as cached
                else:
                    from runtime.dense_q4 import build_stack as cached
                paths = list(sys.path)
                self.assertTrue(Path(cached.__file__).resolve().is_relative_to(ROOT))
                with self.assertRaisesRegex(ValueError,"source"):
                    runpy.run_path(str(self.out/"runtime/kl1/operators.py"))
                self.assertEqual(sys.path, paths)
                self.assertIs(sys.modules["runtime."+target],cached)
        verify(self.out, expected=pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=Path, default=ROOT)
    options, argv = parser.parse_known_args()
    ROOT = options.root.resolve(strict=True)
    unittest.main(argv=[sys.argv[0], *argv])
