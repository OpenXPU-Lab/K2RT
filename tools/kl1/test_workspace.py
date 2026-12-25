# SPDX-License-Identifier: Apache-2.0
from io import StringIO
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

module = runpy.run_path(str(Path(__file__).with_name("workspace.py")))
scratch = module["scratch"]
run_host = module["run_host"]


class Tests(unittest.TestCase):
    def test_corpus_is_a_separate_guarded_protocol(self):
        build = runpy.run_path(str(Path(__file__).with_name("build.py")))
        probe = build["cli_capabilities"]
        with tempfile.TemporaryDirectory() as root:
            binary = Path(root) / "k2rt-model"
            binary.write_bytes(b"test")
            pin = build["digest"](binary)
            env = {"LD_LIBRARY_PATH": root}
            with patch.dict(probe.__globals__, run=lambda *a, **kw: b"corpus512\n"):
                self.assertEqual(probe(binary, pin, env, "corpus"), ["corpus512"])
                with self.assertRaises(ValueError):
                    probe(binary, pin, env, "long")
            for stdout in (b"", b"wide1024 wide768\n", b"corpus512", b"corpus512\nextra"):
                with patch.dict(probe.__globals__, run=lambda *a, **kw: stdout):
                    with self.assertRaises(ValueError):
                        probe(binary, pin, env, "corpus")
        for args in (["long", "--corpus", "--accept-header", "LICENSE"],
                     ["short", "--corpus"]):
            argv = ["build.py", args[0], *(["."] * 6), "out", *args[1:]]
            with patch.object(sys, "argv", argv), patch.object(sys, "stderr"):
                with self.assertRaises(SystemExit) as error:
                    build["main"]()
                self.assertEqual(error.exception.code, 2)

    def test_retired_flags_are_rejected_before_build(self):
        module = runpy.run_path(str(Path(__file__).with_name("build.py")))
        for mode in ("queue", "diagnostic"):
            for extra in ([], ["--corpus", "--accept-header", "LICENSE"]):
                argv = ["build.py", "short", *(["."] * 6), "out", *extra, "--qkv-tail", mode]
                stderr = StringIO()
                with self.subTest(mode=mode, extra=extra), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stderr", stderr), self.assertRaises(SystemExit) as error:
                    module["main"]()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("unrecognized arguments: --qkv-tail " + mode, stderr.getvalue())

    def test_loader_output_is_checked_apart_from_capabilities(self):
        load = b"XPURT /tmp/rt/libxpurt.so.1 loaded\n"
        line = b"wide1024 wide768\n"

        def probe(out, err):
            source = f"import os; os.write(2,{err!r}); os.write(1,{out!r})"
            return run_host([sys.executable, "-IB", "-c", source], cwd=".",
                            capture=True, expected_stderr=load)

        self.assertEqual(probe(line, load), line)
        for out, err in ((load + line, b""), (line, load + load),
                         (line, load.replace(b"rt/", b"stale/")), (line, b"unresolved\n"),
                         (line, b"x" * 4096)):
            with self.assertRaises(ValueError):
                probe(out, err)

    def test_long_bundle_protocol_is_measured_and_bound(self):
        build = runpy.run_path(str(Path(__file__).with_name("build.py")))
        identify = build["long_capabilities"]
        with tempfile.TemporaryDirectory() as root:
            cli = Path(root) / "k2rt-model"
            cli.write_bytes(b"first")
            original = build["digest"](cli)
            env = {"LD_LIBRARY_PATH": root}
            with patch.dict(identify.__globals__, run=lambda *args, **kw: b"wide1024 wide768\n"):
                self.assertEqual(identify(cli, original, env), ["wide1024", "wide768"])
            for line in (b"", b"wide1024", b"wide1024 wide768", b"wide768 wide1024\n",
                         b"wide1024 wide768\nnoise", b"wide1024 wide768 wide768\n"):
                with patch.dict(identify.__globals__, run=lambda *args, **kw: line):
                    with self.assertRaises(ValueError):
                        identify(cli, original, env)

            def changed(*args, **kw):
                self.assertEqual(args, (cli, "--capabilities"))
                self.assertEqual(kw, dict(capture=True, env=env,
                                          expected_stderr=b"XPURT " + os.fsencode(
                                              Path(root) / "libxpurt.so.1") + b" loaded\n"))
                cli.write_bytes(b"second")
                return b"wide1024 wide768\n"

            with patch.dict(identify.__globals__, run=changed):
                with self.assertRaises(ValueError):
                    identify(cli, original, env)

    def test_free_on_success_failure_and_reserve(self):
        before = os.environ.copy()
        with tempfile.TemporaryDirectory() as parent:
            sibling = Path(parent) / "user"
            sibling.write_bytes(b"keep")
            for fail in (False, True):
                try:
                    with scratch(parent=parent) as root:
                        self.assertEqual(root.parent, sibling.resolve().parent)
                        (Path(os.environ["XDG_CACHE_HOME"]) / "large").write_bytes(b"a"*4096)
                        if os.name == "posix":
                            (root / "alias").symlink_to(sibling)
                        if fail:
                            raise ArithmeticError
                except ArithmeticError:
                    self.assertTrue(fail)
                self.assertFalse(root.exists())
                self.assertEqual(os.environ.copy(), before)
            with self.assertRaises(OSError):
                with scratch(parent=parent, reserve=1 << 80):
                    self.fail("reserve ignored")
            self.assertEqual(list(Path(parent).iterdir()), [sibling])
            self.assertEqual(sibling.read_bytes(), b"keep")

    def test_receipt(self):
        def run(s):
            return run_host([sys.executable, "-IB", "-c", s], cwd=".", capture=True, limit=24)
        self.assertEqual(run("import sys;sys.stdout.buffer.write(b'ok')"), b"ok")
        with self.assertRaises(OverflowError):
            run("print('a'*1000000)")
        with self.assertRaises(subprocess.CalledProcessError) as exc:
            run("print('b'*70000);raise SystemExit(3)")
        self.assertEqual(exc.exception.returncode, 3)
        self.assertEqual(len(exc.exception.output), 24)


if __name__ == "__main__":
    unittest.main()
