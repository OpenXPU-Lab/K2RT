from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manifest import fixture
from build_plan import deployment, parse, validate, verified


class TestPlan(unittest.TestCase):
    def test_path_free_fixture(self):
        plan = fixture()
        devices = {"schema": "k2rt.main41.devices.v1", "devices": plan.pop("devices")}
        validate(deployment(plan, devices))
        with self.assertRaises(ValueError):
            deployment(plan, {**devices, "ticket": "none"})

    def test_bad_fields(self):
        good = fixture()
        for changes in [
            lambda p: p["model"].update(path="/tmp/example"),
            lambda p: p["model"].update(bytes=True),
            lambda p: p["devices"][1].update(ordinal=0),
            lambda p: p["pools"][2].update(index=0),
            lambda p: p["pools"][1].update(bytes=1024),
            lambda p: p["layers"][0]["gate"].update(format="IQ2_S"),
            lambda p: p["layers"][0]["up"].update(shape=[512, 2048, 256]),
            lambda p: p["layers"][0]["up"].update(at=p["layers"][0]["gate"]["at"]),
            lambda p: p["layers"][0]["up"].update(offset=0),
            lambda p: p["layers"][0]["up"].update(offset=1),
            lambda p: p["layers"][0]["up"].update(pool=1),
            lambda p: p["layers"][0]["id13"].pop("gu1"),
            lambda p: p["layers"][0]["id13"].update(down="8" * 63),
        ]:
            bad = deepcopy(good)
            changes(bad)
            with self.assertRaises(ValueError):
                validate(bad)

    def test_duplicate_and_tamper(self):
        with self.assertRaises(ValueError):
            parse(b'{"schema":1,"schema":1}')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            item = root / "constant.bin"
            item.write_bytes(b"abc")
            digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            self.assertEqual(verified(root, item.name, 3, digest), b"abc")
            item.write_bytes(b"cba")
            with self.assertRaises(ValueError):
                verified(root, item.name, 3, digest)

    @unittest.skipUnless(sys.platform == "linux", "symlink test requires the target Linux host")
    def test_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            item = root / "constant.bin"
            item.write_bytes(b"abc")
            digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            alias = root / "link.bin"
            alias.symlink_to(item)
            with self.assertRaises(ValueError):
                verified(root, alias.name, 3, digest)


if __name__ == "__main__":
    unittest.main()
