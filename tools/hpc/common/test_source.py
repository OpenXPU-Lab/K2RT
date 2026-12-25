# SPDX-License-Identifier: Apache-2.0
"""Host-only checks. Optional local upstream reproduction is documented next to this test."""
import ast
from pathlib import Path
import runpy
import unittest


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = runpy.run_path(str(Path(__file__).with_name("stage.py")))

    def test_exact_host_chain(self):
        scripts = self.tool["recipes"]()
        self.assertEqual([p.name for p in scripts],
                         ["provider.py", "extend.py", "add.py", "patch.py", "extend.py", "row58.py.in"])
        for script in scripts:
            ast.parse(script.read_bytes(), script.name)

    def test_sdk_matches_prebuilt_consumer(self):
        build = runpy.run_path(str(self.tool["GROUP"].parent / "build_stack.py"))
        sdk = build["sdk_pins"](build["RECIPE"].read_bytes())
        self.assertEqual(self.tool["HEADER"], sdk["common_header"])
        self.assertEqual(sdk["common"], "5287d3c31d5f58e7513147d16af1549ac18edd056698b551b73d6e6e958554bd")

    def test_legacy_images_are_comparison_only(self):
        # Work backwards on digest records only, never read or create an old image.
        images = runpy.run_path(str(self.tool["GROUP"].parent / "images.py"))
        base = images["inventory"](374)
        self.assertEqual(set(images["inventory"]()) - set(base), images["EXTRA"])
        pre_fa = {**base, images["FA"]: images["DENY"]}
        self.assertEqual(images["_digest"](pre_fa), images["BUILD_ONLY"])
        stock = dict(pre_fa)
        for suffix, pin in (
            ("sdnn", "913baf888ac97aea0305d207a1436bd59d2676dedf36596f83b2620e63db3d4d"),
            ("pt-tile", "3c028be412f235dec5629cbb4f1323640008c6053ac3b5b2837e5320e0f691df"),
            ("pt", "55ec2f5ff936dc3bc836f749e958c79dde2f991c30c7feeeaf209f037c4a1bc4"),
        ):
            key = f"kunlun-combine-2pass-{suffix}.bin"
            self.assertNotEqual(stock[key], pin)
            stock[key] = pin
        self.assertEqual(images["_digest"](stock),
                         "f400edcded9c04e4b3749b4086241f83175c0e908b55996bda6777fdcfcd15fd")
        for old in (stock, pre_fa, {**stock, images["FA"]: images["REPAIR"]}):
            with self.assertRaises(ValueError):
                images["validate"](old, 374)

    def test_mixed_inputs(self):
        check = self.tool["require_files"]
        data = {"src/a": b"xyz", "src/b": b"abc"}
        digest = self.tool["digest"](data)
        check(dict(reversed(list(data.items()))), digest)
        for wrong in ({"src/a": b"xyz"}, dict(data, other=b""), {**data, "src/b": b"abc\r\n"},
                      {"src/a": b"abc", "src/b": b"xyz"}):
            with self.assertRaises(ValueError):
                check(wrong, digest)

    def test_prerequisites_are_independent(self):
        t = self.tool
        for data, pin in ((b"old", t["AFTER_EVO"]), (b"", t["EVO_INC"])):
            with self.assertRaises(ValueError):
                t["check"](data, pin)
        self.assertEqual(len({t[k] for k in ("ORIGINAL", "RENDERED", "RECIPE")}), 3)


if __name__ == "__main__":
    unittest.main()
