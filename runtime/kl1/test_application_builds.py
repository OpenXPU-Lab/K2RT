# SPDX-License-Identifier: Apache-2.0
"""Host source checks. Do not call a compiler, an SDK or an application."""
from hashlib import sha256
from pathlib import Path
import sys
import json
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
try:
    from runtime.kl1.operators import inventory
    from examples.vision13.archive import verify_sources
finally:
    sys.path.pop(0)


class ApplicationBuilds(unittest.TestCase):
    def test_standalone_recipes(self):
        # The signed archive is optional at build and operator selection time.
        original_open = Path.open

        def without_examples(path, *args, **kwargs):
            if "examples" in path.relative_to(ROOT).parts:
                raise AssertionError("inventory accessed an example")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", without_examples):
            rows = {row["impl_id"]: row for row in inventory()}

        for ident, folder, adapter in (
            ("kl1.w8.linear", "w8a16", "vllm.cpp"),
            ("kl1.w8.gated", "w8a16", "vllm.cpp"),
            ("kl1.vision.resnet50", "vision", "resnet50.cpp"),
        ):
            with self.subTest(impl=ident):
                row = rows[ident]
                base = "runtime/kl1/" + folder + "/"
                self.assertEqual(row["build"], base + "build.sh")
                for field in ("source", "header", "build"):
                    self.assertTrue((ROOT / row[field]).is_file())
                    self.assertNotIn("examples", Path(row[field]).parts)
                self.assertNotIn("examples/", row["constraints"]["validator"])
                script = (ROOT / row["build"]).read_text(encoding="utf8")
                self.assertNotIn("examples/", script)
                self.assertIn(base + adapter, script)
                self.assertIn(row["artifact"], script)
                self.assertIn("ldd -r", script)
                self.assertFalse(row["price_eligible"])
                if folder == "w8a16":
                    self.assertEqual(row["state"], "candidate")
                    self.assertIn(row["source"], script)
                    self.assertIn("-ffp-contract=off", script)
                else:
                    self.assertEqual(row["source"], base + adapter)
                    self.assertIn("runtime/native_arena/arena.cpp", script)
                    self.assertIn("vision-arena-check", script)

    def test_adapter_identity_and_legacy_forwarding(self):
        for legacy, folder, adapter, stamp in (
            ("minicpm", "w8a16", "vllm.cpp",
             "acf58c479bc7a27f3c3beffb43c8dfd8a87bc3bdd543a950a59d3588e8135693"),
            ("vision13", "vision", "resnet50.cpp",
             "c36114f1c6dee79cf2bb100b62a7feac3e42529a41f06329dc9be226f14ff3ec"),
        ):
            with self.subTest(folder=folder):
                entry = ROOT / "examples" / legacy
                src = HERE / folder / adapter
                self.assertEqual(sha256(src.read_bytes()).hexdigest(), stamp)
                lines = (entry / adapter).read_text(encoding="utf8").splitlines()
                code = [line for line in lines if line and not line.startswith("//")]
                self.assertEqual(code, [f'#include "../../runtime/kl1/{folder}/{adapter}"'])
                self.assertIn(f'exec bash runtime/kl1/{folder}/build.sh "$@"',
                              (entry / "build.sh").read_text(encoding="utf8"))

    def test_original_vision_keys(self):
        example = ROOT / "examples/vision13"
        record = json.loads((example / "recorded-pd0-overlap.json").read_bytes())
        verify_sources(record)
        sources = record["sources"]
        key = "src/examples/vision13/resnet50.cpp"
        for altered in (dict(sources, **{key: "0" * 64}),
                        {k: v for k, v in sources.items() if k != key},
                        dict(sources, **{"src/unexpected": sources[key]})):
            with self.assertRaises(ValueError):
                verify_sources({"sources": altered})


if __name__ == "__main__":
    unittest.main()
