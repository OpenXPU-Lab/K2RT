# SPDX-License-Identifier: Apache-2.0
"""Offline checks only. No C++ compiler, link editor, executable or SDK is used."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
driver = runpy.run_path(str(HERE / "build_stack.py"))


class Build(unittest.TestCase):
    def test_model_link_receipts(self):
        script = (ROOT / "frameworks/ggml/model/build.sh").read_text()
        code = script.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pins.json"

            def accept(doc):
                raw = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()
                path.write_bytes(raw)
                result = subprocess.run([sys.executable, "-IB", "-", path,
                                         sha256(raw).hexdigest(), "short", ROOT],
                                        input=code.encode(), capture_output=True)
                return result.returncode == 0 and result.stdout.split() == [
                    doc["rust"].encode(), doc["dense"].encode()]

            def receipt(name):
                return json.loads((ROOT / f"runtime/kl1/evidence/{name}-short.json").read_bytes())

            ordinary = receipt("guarded-release")
            self.assertTrue(accept(ordinary))
            for label in ("qkv-queue", "qkv-diagnostic"):
                retired = receipt(label)
                self.assertFalse(accept(retired))
                self.assertFalse(accept({**ordinary, "dense": retired["dense"],
                                         "builds": retired["builds"]}))
                self.assertFalse(accept({**ordinary, "qkv_tail": None}))

    def test_retired_flags_are_rejected(self):
        args = [str(ROOT), "common", "xre", "xdnn", "rust", "a"*64, "images", "out"]
        for mode in ("diagnostic", "queue"):
            for flag in (["--qkv-tail", mode], ["--qkv-tail=" + mode]):
                with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    driver["parse"](args + ["--capture", *flag])

    def test_retired_build_receipts_are_rejected(self):
        evidence = ROOT / "runtime/kl1/evidence/guarded-release-short.json"
        ordinary = json.loads(evidence.read_bytes())
        ordinary["linkage_schema"] = driver["LINKAGE"]
        ordinary["linkage"] = driver["linkage_digest"](ordinary)

        def verify(record):
            wire = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
            return driver["read_stack_build"](wire, expected_sha256=sha256(wire).hexdigest())

        self.assertEqual(verify(ordinary), ordinary)
        for field in ("qkv_tail", "queue_sources", "base_recipe"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify({**ordinary, field: None})
        with self.assertRaises(ValueError):
            verify({**ordinary, "source_manifest":
                    "dea5900809a7e1afd10c30b5914c1e3125cdb5263afdd74199489eef7f4a9806"})
        for recipe in ("7bcf576a88383d96f3893704a153fcb32e7cfe19c64725edc41bca6a777a56da",
                       "b82377cfd6fee5b8b424337ce4ee1529b19ae8df8e9c5948be98a7591abc5c4a"):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                verify({**ordinary, "recipe": recipe})

        for dense in ("c6f2e0c1be0c0e8b76191c85cee3582c99545fecf949a7b9c29765361fa91b9a",
                      "d541d5cc89a13e9b1820f31db140d48a5293e231c25d60faa3592db487e169d4"):
            record = {**ordinary, "dense": dense, "builds": [dense, dense]}
            record["linkage"] = driver["linkage_digest"](record)
            with self.subTest(dense=dense), self.assertRaises(ValueError):
                verify(record)

    def test_selection(self):
        args = [str(ROOT), "common", "xre", "xdnn", "rust", "a"*64, "images", "out"]
        for extra, mode, width in (([], "capture", "short"), (["--long"], "capture", "long"),
                                   (["--plain"], "plain", "short"), (["--groups"], "groups", "short"),
                                   (["--long", "--capture"], "capture", "long")):
            options = driver["parse"](args + extra)
            self.assertEqual((options.mode, options.width), (mode, width))
            cmd = driver["command"](options)
            self.assertEqual(cmd[0], "bash")
            self.assertEqual(Path(cmd[1]), ROOT / "runtime/kv_cache/kl1/build.sh")
            self.assertEqual(cmd[7], width)
            self.assertEqual(cmd[9:], [] if mode == "plain" else ["--"+mode])
            self.assertNotIn("examples/", " ".join(map(str, cmd)))

    def test_resolved_paths(self):
        # The unmodified build's actual verifier, fed linkage text, not DSOs.
        check = HERE / "flash/verify-link.py"
        with TemporaryDirectory() as tmp:
            td = Path(tmp)
            rust, common, xre, xdnn = (td / n for n in ("rust", "common", "xre", "xdnn"))
            files = {"libk2rt.so": rust, "libkunlunk200.so.0": common / "lib/libkunlunk200.so",
                     "libxpurt.so.1": xre / "lib64/libxpurt.so.1", "libxpuapi.so": xdnn / "libxpuapi.so"}
            for path in files.values():
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
            lines = [f" {name} => {path} (0x0)\n" for name, path in files.items()]
            log = td / "resolver.txt"
            log.write_text("".join(lines))
            with patch.object(sys, "argv", [str(check), *map(str, (log, rust, common, xre, xdnn))]):
                verify = runpy.run_path(str(check))["main"]
                with redirect_stdout(StringIO()) as log_text:
                    verify()
                self.assertIn("PASS direct provider mappings", log_text.getvalue())
                for bad in (lines + lines[:1], lines[1:],
                            [lines[0].replace(str(rust), str(files["libxpurt.so.1"])), *lines[1:]]):
                    log.write_text("".join(bad))
                    with self.assertRaises(ValueError):
                        verify()

    def test_relocated_link_evidence(self):
        # The same verifier must accept both installations. Their raw loader
        # reports and the resolved paths are expected to differ.
        check = HERE / "flash/verify-link.py"
        stable = driver["linkage_digest"]
        sha = driver["digest"]
        with TemporaryDirectory() as tmp:
            results = []
            for slot in ("a", "b"):
                root = Path(tmp) / slot
                rust = root / "libk2rt.so"
                common = root / "lib/libkunlunk200.so"
                xre = root / "lib64/libxpurt.so.1"
                xdnn = root / "libxpuapi.so"
                files = {"libk2rt.so": rust, "libkunlunk200.so.0": common,
                         "libxpurt.so.1": xre, "libxpuapi.so": xdnn}
                for name, path in files.items():
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(name.encode())
                log = root / "ldd.log"
                lines = [f"{k} => {v} (0x{slot}000)\n" for k, v in files.items()]
                log.write_text("".join(lines if slot == "a" else reversed(lines)))
                argv = list(map(str, (check, log, rust, root, root, root)))
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                    runpy.run_path(str(check))["main"]()

                def report():
                    return dict(rust=sha(rust), dense="1"*64, exports="2"*64,
                                stack_abi="1.3", linkage_schema=driver["LINKAGE"],
                                sdk=dict(common=sha(common), xre=sha(xre), xdnn=sha(xdnn)))

                results.append((sha(log), stable(report())))
            self.assertNotEqual(results[0][0], results[1][0])
            self.assertEqual(results[0][1], results[1][1])
            expected = results[1][1]
            for path in files.values():
                data = path.read_bytes()
                path.write_bytes(data + b"changed")
                self.assertNotEqual(stable(report()), expected)
                path.write_bytes(data)
            for key, value in (("dense", "a"*64), ("exports", "b"*64), ("stack_abi", "1.1")):
                self.assertNotEqual(stable({**report(), key: value}), expected)
            with self.assertRaises(ValueError):
                stable({**report(), "linkage_schema": "old"})
            with self.assertRaises(ValueError):
                stable({**report(), "rust": "invalid"})
            # Even a matching ELF header and filename cannot replace an
            # already pinned provider with different bytes.
            rust.write_bytes(b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00\x3e\x00")
            original = sha(rust)
            driver["check_rust"](rust, original)
            rust.write_bytes(rust.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                driver["check_rust"](rust, original)

    def test_historical_manifests_do_not_migrate_implicitly(self):
        evidence = ROOT / "runtime/kl1/evidence"
        for width in ("short", "long"):
            old, new = [json.loads((evidence / f"{rev}-{width}.json").read_bytes())
                        for rev in ("guarded-release", "model-terminal")]
            self.assertNotEqual(old["linkage"], new["linkage"])
            with self.assertRaises(ValueError):
                driver["linkage_digest"](old)
            def project(r):
                return driver["linkage_digest"](dict(r, linkage_schema=driver["LINKAGE"]))
            self.assertEqual(project(old), project(new))

    def test_pins(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "fake"
            src.write_bytes(b"not a library")
            check = driver["check_rust"]
            with self.assertRaisesRegex(ValueError, "digest"):
                check(src, "0"*64)
            with self.assertRaisesRegex(ValueError, "ELF"):
                check(src, sha256(src.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                driver["fresh"](Path(tmp))
            script = ROOT / "runtime/kv_cache/kl1/build.sh"
            source = script.read_bytes()
            pins = driver["sdk_pins"](source)
            self.assertEqual(len(pins), 5)
            self.assertEqual(pins["common"], "5287d3c31d5f58e7513147d16af1549ac18edd056698b551b73d6e6e958554bd")
            with self.assertRaises(ValueError):
                driver["sdk_pins"](source+b"\n")

    def test_external_inputs(self):
        # Same generated Dense unit, different separately compiled arena.
        collect = driver["external_sources"]
        current = collect(ROOT)
        arena = "runtime/native_arena/arena.cpp"
        core = "include/k2rt_core.h"
        self.assertTrue({arena, "include/k2rt.h", "include/k2rt_buffer.h",
                         "include/k2rt_pool.h", "include/k2rt_native_arena.h",
                         "runtime/admission/gate.h"} <= set(current))
        with TemporaryDirectory() as tmp:
            tree = Path(tmp)
            for name in current:
                path = tree / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes((ROOT / name).read_bytes())
            self.assertEqual(collect(tree), current)
            (tree / arena).write_text('#include "k2rt_native_arena.h"\n')
            old = collect(tree)
            self.assertNotIn(core, old)
            (tree / arena).write_text('#include "k2rt_native_arena.h"\n// revised\n')
            self.assertNotEqual(collect(tree)[arena], old[arena])
            (tree / arena).write_text('#include "k2rt_native_arena.h"\n#include "k2rt_core.h"\n')
            if not (tree / core).exists():
                with self.assertRaises(ValueError):
                    collect(tree)
            (tree / core).write_text('#include "k2rt.h"\n')
            self.assertIn(core, collect(tree))
            (tree / arena).with_name("k2rt_core.h").write_text("// shadow\n")
            with self.assertRaises(ValueError):
                collect(tree)

    def test_sources(self):
        render = runpy.run_path(str(ROOT / "runtime/kv_cache/kl1/render.py"))["render"]
        with TemporaryDirectory() as tmp:
            for mode in ("plain", "groups", "capture"):
                path = Path(tmp) / mode
                render(ROOT, path, groups=(mode != "plain"), capture=(mode == "capture"))
                manifest = driver["check_source"](path, mode)
                headers = {name for f in path.iterdir() for name in
                           re.findall(r'(?m)^[ \t]*#[ \t]*include\s*"([^"]+)"', f.read_text("utf8"))
                           if not (path / name).is_file()}
                self.assertEqual(headers, {"k2rt.h", "gate.h", "k2rt_native_arena.h"})
                self.assertEqual(len(manifest), 64)
                with self.assertRaises(ValueError):
                    driver["check_source"](path, "groups" if mode == "plain" else "plain")
                (path / "stray").write_text("unreviewed")
                with self.assertRaises(ValueError):
                    driver["check_source"](path, mode)


if __name__ == "__main__":
    unittest.main()
