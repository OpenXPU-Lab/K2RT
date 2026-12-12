import csv
from pathlib import Path
import sys
import tempfile
import unittest
import copy

from replay import read
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/admission'))
from inspect_kl1 import inspect,layout,validate,check_image,PINS,RETIRED
from trace_gate import verify_trace
from transfer64 import transfer64
from allgather64 import allgather64
from copy_only import verify as copy_only

ROOT=Path(__file__).resolve().parents[3]
E=ROOT/'evidence'
DEVICE=E/'device'


class Gates(unittest.TestCase):
    def test_footprint_and_abi(self):
        for profile in ['fixed','rows16']:
            base=layout(profile)
            self.assertEqual(validate(base),base)
            for k,v in [('pd',0),('pd',True),('pc',4),('geometry',[1,16]),('model',1),('words',3),
                        ('guard_bytes',0),('alignment',32),('on_device',False),('stream','default'),
                        ('slots',[192,4288,192,2176,256,500,340]),('order',['x','w1','tmp','w2','y','q1','q2']),
                        ('stages',[['x','w1','tmp'],['x','w2','y']]),('pointers',[[0,8],[8,8],[8,8]])]:
                with self.assertRaises(ValueError):validate(dict(base,**{k:v}))

    def test_identity_and_rejected_padding(self):
        for profile,folder in [('fixed','fixed-images'),('rows16','images')]:
            path=E/'compiler'/folder
            if not path.exists():self.skipTest('compiler evidence tree required')
            self.assertEqual(inspect(profile,path)['device_verified'],False)
            for i,pin in enumerate(PINS[profile],1):
                raw=(path/f'q{i}.bin').read_bytes()
                good=raw+bytes(pin[1]-pin[0])
                check_image(raw,good,pin)
                for bad in [raw,good[:-1],good+b'\0',good[:-1]+b'\x01',bytes(pin[1])]:
                    with self.assertRaises(ValueError):check_image(raw,bad,pin)
                with self.assertRaises(ValueError):check_image(raw[:-4]+bytes(4),good,pin)

    def test_wrong_stage_transfers_and_order(self):
        path=DEVICE/'rows-single-01/native/xre.csv'
        if not path.exists():self.skipTest('device evidence tree required')
        with path.open(encoding='ascii',newline='') as fp:
            rows=list(csv.DictReader(fp))
        self.assertEqual(verify_trace(path,'rows16',1)['launches'],2)
        with tempfile.TemporaryDirectory() as tmp:
            for index,k,v in [(0,'a',0),(2,'a',892),(6,'b',rows[2]['b']),(17,'a',892),(19,'b',892),
                              (21,'a',3),(22,'b',8),(27,'c',64),(30,'a',rows[19]['c']),(31,'a',0),
                              (-2,'a',rows[-3]['a']),(-1,'rc',78)]:
                bad=copy.deepcopy(rows)
                bad[index][k]=str(v)
                t=Path(tmp)/'xre.csv'
                with t.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=rows[0].keys())
                    w.writeheader()
                    w.writerows(bad)
                with self.assertRaises(ValueError,msg=(index,k,v)):verify_trace(t,'rows16',1)

    def test_do_not_load_untrusted_endpoint(self):
        for src,dst,v in [(0,0,bytes(64)),(1,2,bytes(64)),(0,1,bytes(63)),(1,0,bytes(65)),(False,1,bytes(64))]:
            with self.assertRaises(ValueError):transfer64(src,dst,v,worker='missing-worker')
        for blocks in [[bytes(64)], [bytes(64),bytes(63)], [bytearray(64),bytes(64)]]:
            with self.assertRaises(ValueError):allgather64(blocks,'missing-worker','unreachable')

    def test_real_sdk_launch_import_is_not_copy_only(self):
        path=E/'compiler/release/k2rt-kl1'
        if not path.exists():self.skipTest('compiler evidence tree required')
        with self.assertRaises(ValueError):copy_only(path,None)
        self.assertEqual(len(RETIRED),5)


if __name__=='__main__':unittest.main()
