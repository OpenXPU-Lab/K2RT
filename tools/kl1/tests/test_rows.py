"""Check the row partition contract before attempting a vendor build."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import rows16

class Layout(unittest.TestCase):
    def test_coverage(self):
        for stage in (1,2):
            rows=[rows16.tile(stage,c,k) for c in range(4) for k in range(16)]
            active=[r for r in rows if r]
            self.assertEqual(len(active),16)
            self.assertEqual([r["out"] for r in active],[(64*i,64) for i in range(16)])
            width=256 if stage==1 else 128
            self.assertEqual([r["weight"] for r in active],[(width*i,width) for i in range(16)])
            self.assertTrue(all(r["x"]==(0,64 if stage==1 else 1024) for r in active))
            if stage==1:
                self.assertTrue(all(r["shifts"]==(4096,64) for r in active))
    def test_no_alias(self):
        for worker in range(16):
            data=bytearray(1024)
            data[64*worker+4]=1
            with self.assertRaises(ValueError): rows16.compact(data,4)
            data[64*worker+4]=0
            data[64*worker+8]=1
            with self.assertRaises(ValueError): rows16.compact(data,8)
    def test_packing(self):
        for n in (4,8):
            b=b"".join(bytes([i])*n+bytes(64-n) for i in range(16))
            self.assertEqual(rows16.compact(b,n),b"".join(bytes([i])*n for i in range(16)))
            with self.assertRaises(ValueError): rows16.compact(b[:-1],n)
        with self.assertRaises(ValueError): rows16.tile(3,0,0)
        with self.assertRaises(ValueError): rows16.tile(1,4,0)
        with self.assertRaises(ValueError): rows16.tile(1,0,16)
if __name__=="__main__":
    unittest.main()
