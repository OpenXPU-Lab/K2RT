# SPDX-License-Identifier: Apache-2.0
"""Synthetic overlay, profile and prefill contracts. No model or provider needed."""

import importlib.util
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Prefill(unittest.TestCase):
    def test_contract_and_order(self):
        planner = load('prefill-plan')
        routes = [[(slot + row) % 9 for slot in range(8)] for row in range(7)]
        raw = planner.plan(routes, 'iq3_s', 'raw_f32_ordered', 'down', (512, 2048))
        ranked = {(slot['row'], slot['slot']): group['expert'] for group in raw['groups'] for slot in group['scatter']}
        self.assertEqual(ranked, {(row, slot): expert for row, ids in enumerate(routes)
                                  for slot, expert in enumerate(ids)})
        self.assertGreater(raw['theoretical_m4_groups'], 0)
        self.assertTrue(raw['m4_component_supported'])
        self.assertEqual(raw['raw_down_view']['peak_x_bytes'], 4 * 512 * 4)
        self.assertEqual(raw['raw_down_view']['peak_y_bytes'], 4 * 2048 * 4)
        q8 = planner.plan(routes, 'iq3_s', 'q8_k', 'down', (512, 2048))
        self.assertTrue(all(group['rows'] == 1 for group in q8['groups']))
        self.assertNotIn('raw_down_view', q8)
        self.assertEqual(q8['theoretical_m4_groups'], raw['theoretical_m4_groups'])
        with self.assertRaises(ValueError):
            planner.plan([[7] * 8], 'iq3_s', 'raw_f32_ordered', 'down', (512, 2048))


class Profile(unittest.TestCase):
    def test_histogram_and_attribution(self):
        reader = load('profile-report')
        data = '''K2RT42_STEP step=4 event=begin tokens=5 outputs=1 input_us=5
K2RT41_CPU graph=9 nodes=4 cpu_ops=3 routed_cpu=1 routed_cpu_rows=1 routed_abi=0 samples=2 threads=4
K2RT42_OPS graph=9 layer=3 op=SQR count=1 fused=1 wall_us=5
K2RT42_OPS graph=9 layer=-1 op=GET_ROWS count=1 fused=0 wall_us=9
K2RT42_ROUTES graph=9 layer=3 rows=4 rejected=0 hits=0:4,1:4,2:4,3:4,4:4,5:4,6:4,7:4
K2RT42_STEP step=4 event=end status=0 graph_submit_us=67
'''
        graphs, steps = reader.read_profile(StringIO(data))
        self.assertEqual(steps[4]['cpu_graphs'], [9])
        self.assertEqual(graphs[9]['routes'][3]['complete_m4'], 8)
        self.assertEqual(graphs[9]['measured_op_wall_us'], 14)
        with self.assertRaises(ValueError):
            reader.read_profile(StringIO(data.replace('7:4', '7:2')))


class Overlay(unittest.TestCase):
    def test_shared_boundary_and_hash_rejection(self):
        tool = load('token-overlay')
        page = tool.PAGE
        data = bytes((position // 253) % 256 for position in range(8 * page))
        with TemporaryDirectory(prefix='k2rt42-token-test-') as temporary:
            root = Path(temporary).resolve()
            model = root / 'model'
            model.write_bytes(data)
            prior = root / 'prior.pages'
            prior.write_bytes(data[2 * page:3 * page])
            prior_map = root / 'map.txt'
            ident = ' '.join(map(str, tool.identity(model.stat())))
            prior_map.write_text(f'{model}\n{ident}\n{prior} 0 {2 * page} {page}\n')
            offset = page + 32
            spec = dict(name='token_embd.weight', format='BF16', shape=[2048, 5], offset=offset,
                        size=5 * page, sha256=tool.digest(data[offset:offset + 5 * page]))
            # Keep the 2 GiB production reserve independent of the test tmpfs size.
            with patch.object(tool.shutil, 'disk_usage') as usage:
                usage.return_value.free = tool.RESERVE + 3 * page
                with self.assertRaisesRegex(ValueError, 'free disk space'):
                    tool.overlay(model, prior_map, root / 'full', spec, 1, [2], 1)
                self.assertFalse((root / 'full').exists())
                usage.return_value.free += page
                receipt = tool.overlay(model, prior_map, root / 'overlay', spec, 1, [2], 1)
                self.assertEqual(receipt['requested_bytes'], 4 * page)
                self.assertEqual(receipt['added_bytes'], 3 * page)
                merged = root / 'overlay/map.txt'
                self.assertEqual(tool.digest(merged.read_bytes()), receipt['combined_map_sha256'])
                for begin, end, line in tool.parse_map(merged, model, tool.identity(model.stat())):
                    backing, local, *_ = line.rsplit(maxsplit=3)
                    self.assertEqual(Path(backing).read_bytes()[int(local):int(local) + end - begin], data[begin:end])
                with self.assertRaises(ValueError):
                    tool.overlay(model, prior_map, root / 'reject', {**spec, 'sha256': '0' * 64}, 1, [], 1)
                self.assertFalse((root / 'reject').exists())


if __name__ == '__main__':
    unittest.main()
