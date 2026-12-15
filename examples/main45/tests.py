"""Host-only asset validation tests. The fabricated images never leave the temporary directory."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify


class AssetChecks(unittest.TestCase):
    def test_image_pins_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            sources = [root / label for label in ("a.raw", "b.raw", "c.raw")]
            destination = root / "loaders"
            destination.mkdir()
            pins = []
            for index, source in enumerate(sources, 1):
                raw = bytes([index]) * 62
                source.write_bytes(raw)
                pins.append((f"{index}.bin", 64, verify.digest(raw + bytes(2)), verify.digest(raw)))
            with patch.object(verify, "IMAGES", pins):
                sources[2].write_bytes(bytes(62))
                with self.assertRaisesRegex(ValueError, "3.bin"):
                    verify.verify_images(sources, destination)
                self.assertEqual(list(destination.iterdir()), [])
                sources[2].write_bytes(bytes([3]) * 62)
                self.assertEqual(verify.verify_images(sources, destination), ["1.bin", "2.bin", "3.bin"])
                self.assertEqual((destination / "3.bin").read_bytes(), bytes([3]) * 62 + bytes(2))
                with self.assertRaises(FileExistsError):
                    verify.verify_images(sources, destination)

    def test_real_plan_rejects_missing_assets(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, "encode.bin"):
                verify.stage_assets(Path(root), Path(root))
            self.assertEqual(list(Path(root).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
