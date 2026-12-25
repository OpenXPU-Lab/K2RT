# SPDX-License-Identifier: Apache-2.0
"""Only metadata and synthetic, empty temp directories. Never load a device image."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

images = runpy.run_path(str(Path(__file__).with_name("images.py")))
pins, check = images["inventory"], images["validate"]
fa = images["FA"]


class Images(unittest.TestCase):
    def test_arms(self):
        small, full = pins(374), pins()
        self.assertEqual(len(full), 384)
        self.assertEqual(len(small), 374)
        self.assertEqual(set(full) - set(small), images["EXTRA"])
        self.assertTrue(small.items() <= full.items())
        self.assertEqual(check(small, 374), images["BASE"])
        self.assertEqual(check(full, 384), images["LIVE"])
        for wrong, count in ((small, 384), (full, 374), (small, 373), (full, True)):
            with self.assertRaises(ValueError):
                check(wrong, count)

    def test_repairs(self):
        for count in (374, 384):
            original = pins(count)
            self.assertNotIn(images["DENY"], original.values())
            for name, pin in ((fa, images["DENY"]), (fa, "a"*64), (next(iter(original)), "b"*64)):
                with self.assertRaises(ValueError):
                    check({**original, name: pin}, count)
        full = pins()
        for name in images["EXTRA"]:
            with self.assertRaises(ValueError):
                check({**full, name: "c"*64}, 384)
        with self.assertRaises(ValueError):
            check({**full, "../extra": "d"*64}, 384)

    def test_directory_and_loader(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                images["check_images"](Path(tmp))
        self.assertEqual(images["loader_bytes"](16128), 16384)
        for invalid in (0, -1, 16129, True):
            with self.assertRaises(ValueError):
                images["loader_bytes"](invalid)


if __name__ == "__main__":
    unittest.main()
