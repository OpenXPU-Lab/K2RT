"""Adversarial checks using the exact archived compiler outputs and R3 capture."""
import copy
import json
import os
from pathlib import Path
import unittest

from checked_iq2_source import checked_source
from image_review import SRC, catalog, read_files, review_bytes
from r3_image_review import audit, event, raw, unpack


class ImageReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = catalog()
        root = Path(os.environ["K2RT_IMAGE_ARTIFACT_ROOT"]).resolve(strict=True)
        cls.files = {k: read_files(p, root) for k, p in cls.data["profiles"].items()}

    def test_all_three_origins_and_uses(self):
        for name, profile in self.data["profiles"].items():
            for use in profile["uses"]:
                with self.subTest(name=name, use=use):
                    verified = review_bytes(profile, profile["route"], use, self.files[name],
                                            self.data["toolchain"]["tools"])
                    self.assertFalse(verified["device_execution_authorized"])

    def test_mutated_route_and_unknown_use(self):
        for name, profile in self.data["profiles"].items():
            route = profile["route"]
            for key, value in route.items():
                invalid = value + 1 if isinstance(value, int) else value + "_unknown"
                with self.subTest(name=name, field=key), self.assertRaisesRegex(ValueError, "route mismatch"):
                    review_bytes(profile, dict(route, **{key: invalid}), "dispatch",
                                 self.files[name], self.data["toolchain"]["tools"])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unsupported image use"):
                review_bytes(profile, route, "prefill", self.files[name], self.data["toolchain"]["tools"])

    def test_artifact_substitution_and_missing_provenance(self):
        for name, profile in self.data["profiles"].items():
            artifacts = self.files[name]
            for kind, data in artifacts.items():
                replacement = bytes([data[0] ^ 1]) + data[1:]
                with self.subTest(name=name, kind=kind), self.assertRaisesRegex(ValueError, f"artifact {kind}"):
                    review_bytes(profile, profile["route"], "dispatch", dict(artifacts, **{kind: replacement}),
                                 self.data["toolchain"]["tools"])
            without_receipt = {k: v for k, v in artifacts.items() if k != "receipt"}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "missing compiler"):
                review_bytes(profile, profile["route"], "dispatch", without_receipt, self.data["toolchain"]["tools"])

    def test_untrusted_route_types_and_transfer_padding(self):
        profile = self.data["profiles"]["iq2-external"]
        artifacts = self.files["iq2-external"]
        with self.assertRaisesRegex(ValueError, "route mismatch"):
            review_bytes(profile, dict(profile["route"], rows=True), "dispatch", artifacts,
                         self.data["toolchain"]["tools"])
        wrong = copy.deepcopy(profile)
        wrong["extent_sha256"] = wrong["files"]["payload"]["sha256"]
        with self.assertRaisesRegex(ValueError, "upload extent"):
            review_bytes(wrong, profile["route"], "dispatch", artifacts, self.data["toolchain"]["tools"])

    def test_unknown_loader_source(self):
        src = (SRC / "tensor/grouped_iq/single.c").read_bytes()
        self.assertIn(b"image_admits", checked_source(src))
        with self.assertRaisesRegex(ValueError, "unrecognized IQ2 loader source"):
            checked_source(src + b"\n")


class R3Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = Path(os.environ["K2RT_R3_DEVICE_RECORDS"]).resolve(strict=True)
        cls.source = Path(os.environ["K2RT_R3_MODEL_SOURCE"]).resolve(strict=True)

    def test_originals(self):
        result = audit(self.device, self.source)
        self.assertEqual(result["actual_task"]["token"], 2131810)
        self.assertEqual(result["prefill"]["source_handle"], "g.ufn6")
        self.assertFalse(result["conditional_decode"]["observed_launch"])
        self.assertIsNone(result["fault_pc"])
        self.assertIsNone(result["device_readback_sha256"])

    def test_wrong_attribution_and_source_bytes(self):
        fault = json.loads((self.device / "r3-fault-02.json").read_bytes())
        errtask = raw(fault, 1, "errtask")
        queue = raw(fault, 1, "tqinfo")
        journal = fault["journal"]["stdout"].encode()
        for token in (b"2131810", b"_Z9k_unpack6", b"0x62af6d540", b"0x6d8"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "evidence disagrees"):
                event(errtask, queue.replace(token, token + b"1"), journal)
        artifact = json.loads((self.device / "r3-sources-01.json").read_bytes())
        included, = [v for k, v in artifact["files"].items() if k.endswith("unpack6_code.inc")]
        embedded, = artifact["embedded"]
        with self.assertRaisesRegex(ValueError, "payload mismatch"):
            unpack(included, dict(embedded, bytes_hex="ff" * embedded["size"]))


if __name__ == "__main__":
    unittest.main()
