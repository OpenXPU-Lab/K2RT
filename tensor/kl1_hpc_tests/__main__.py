# SPDX-License-Identifier: Apache-2.0
"""Run the public standard-library CPU qualification suite."""

import unittest


SUITE = tuple(f"tensor.kl1_hpc_tests.{module}" for module in ("test_vector", "test_rms_peak", "test_attn_dot"))
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(SUITE))
raise SystemExit(0 if result.wasSuccessful() else 1)
