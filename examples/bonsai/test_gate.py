"""Offline checks, including corrupted catalog and stale tile rejection."""
import json
from pathlib import Path
import sys
import unittest
from verify import check_catalog, verify, compact
from hashlib import sha256

class GateTests(unittest.TestCase):
    def test_catalog(self):
        root = Path(sys.argv[1])
        catalog = (root/"device/bonsai-catalog.json").read_bytes()
        self.assertEqual(check_catalog(catalog), (605245792,19496960))
        for field,value in (("offset", 594124832),("type_id",0),("shape",[17408,5120])):
            changed = json.loads(catalog)
            changed["directory"][7][field] = value
            with self.assertRaises(ValueError):
                check_catalog(json.dumps(changed).encode())
        dense = compact((root/"packed/expected.bin").read_bytes())
        self.assertEqual(len(dense),128)
        self.assertEqual(sha256(dense).hexdigest(), FIRST)
        with self.assertRaises(ValueError):
            compact(bytes([1])*1024)

if __name__ == "__main__":
    from verify import FIRST
    unittest.main(argv=[sys.argv[0]])
