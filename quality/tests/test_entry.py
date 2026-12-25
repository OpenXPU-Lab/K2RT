# SPDX-License-Identifier: Apache-2.0
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check
from k2rt_quality.block import SOURCE
from k2rt_quality.integrity import sha
from test_wikitext import FIRST, CONTRACT


class Entry(unittest.TestCase):
    def invoke(self, *args):
        stdout = StringIO()
        with patch.object(sys, "argv", ["check.py", *map(str, args)]), redirect_stdout(stdout):
            code = check.main()
        return code, json.loads(stdout.getvalue())

    def test_summary(self):
        code, report = self.invoke("summary", "m", HERE/"mini-first.json", FIRST, CONTRACT)
        self.assertEqual(code, 2)
        self.assertIsNone(report["metrics"])
        with self.assertRaises(ValueError):
            self.invoke("summary", "m", HERE/"mini-first.json", "0"*64, CONTRACT)
        code, geometry = self.invoke("geometry", "m")
        self.assertEqual((code, geometry["targets"]), (0, report["expected"]))

    def test_native_sources(self):
        native = HERE.parent/"native"
        self.assertEqual(sha((native/"cpu_block.cpp").read_bytes()), SOURCE)
        self.assertEqual(sha((native/"matrix.cpp").read_bytes()),
                         "d299fd538726a705e24c3572c9d73afef1f0b0b95008d8fae3713f1660cb6062")
