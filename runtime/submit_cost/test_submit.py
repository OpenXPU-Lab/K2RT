"""Host-only SDK fixture and adversarial receipt tests. No real-device command."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from verify_submit import verify, split, quantiles

class Accounting(unittest.TestCase):
    def test_only_exact_nested_intervals_are_excluded(self):
        spans = [[k, 110+i*10, 115+i*10] for i, k in enumerate([1,2,3,4,5,6]*2)]
        self.assertEqual(split(100, 300, spans), (60, 140))
        for bad in (spans[:-1], spans[1:]+spans[:1],
                    [[1, 90, 111]]+spans[1:], [[1, 110, 124]]+spans[1:],
                    spans[:-1]+[[6, 220, 305]], spans[:-1]+[[6, 220, 215]]):
            with self.assertRaises(ValueError):
                split(100, 300, bad)

    def test_nearest_rank(self):
        self.assertEqual(quantiles(list(range(20,0,-1))),
                         dict(n=20, total_ns=210, p50_ns=10, p95_ns=19, max_ns=20))

@unittest.skipUnless(os.environ.get('K2RT_SUBMIT_MOCK'), 'requires offline Linux build')
class Host(unittest.TestCase):
    def run_case(self, stage, fault=''):
        root = Path(os.environ['K2RT_SUBMIT_MOCK'])
        self.assertEqual(Path(os.environ['LD_LIBRARY_PATH'].split(':')[0]), Path('/scheduler/mock'))
        folder = root / (fault or stage)
        folder.mkdir()
        with (folder/'stdout.log').open('wb') as out, (folder/'stderr.log').open('wb') as err:
            result = subprocess.run([root.parent/'release/k2rt-submit', stage], cwd=folder,
                                    env=dict(os.environ, K2RT_TEST_FAULT=fault), stdout=out, stderr=err)
        self.assertEqual(result.returncode, 1 if fault else 0, (folder/'stderr.log').read_text())
        return folder

    def test_full_and_invalid_evidence(self):
        for stage in ('audit','single','full'):
            folder = self.run_case(stage)
            result = verify(folder, stage)
            self.assertEqual(result['launches'], {'audit':0,'single':2,'full':256}[stage])
        self.assertEqual(result['timing']['runtime_extra']['n'], 56)
        receipt = json.loads((folder/'receipt.json').read_text())
        with tempfile.TemporaryDirectory() as where:
            test = Path(where)
            for name in ('stderr.log','stdout.log','outputs.bin','receipt.json'):
                (test/name).write_bytes((folder/name).read_bytes())
            for mutate in (lambda x: x.update(consumed=0),lambda x: x.update(frees=6),
                           lambda x: x['rows'].pop(),lambda x: x['rows'][5].update(through=1),
                           lambda x: x['rows'][5].update(serial=0),
                           lambda x: x['rows'][5]['sdk'].pop(),
                           lambda x: x['rows'][5].update(end=1)):
                changed = copy.deepcopy(receipt)
                mutate(changed)
                (test/'receipt.json').write_text(json.dumps(changed))
                with self.assertRaises(ValueError): verify(test, 'full')
            (test/'receipt.json').write_text(json.dumps(receipt))
            (test/'outputs.bin').write_bytes((test/'outputs.bin').read_bytes()[192:])
            with self.assertRaises(ValueError): verify(test, 'full')

    def test_no_publication_on_failures(self):
        for fault in ('pci','switch','tail','bind','guard','first-arg','second-arg',
                      'launch','wait','upload','download','free'):
            with self.subTest(fault=fault):
                folder = self.run_case('single', fault)
                self.assertFalse((folder/'receipt.json').exists())
                self.assertFalse((folder/'outputs.bin').exists())

if __name__ == '__main__':
    unittest.main(verbosity=2)
