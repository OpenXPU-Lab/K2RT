import unittest
from receipt import match_copy

class CopyEvidence(unittest.TestCase):
    def setUp(self):
        self.r=dict(bytes=4096,start_ns=1_000_000_000,completed_ns=1_000_003_000,
                    clock="verified_printk_timebase_ns",owner=7,source_pd=0,destination_pd=1,
                    direct=1,stub=0,synchronized=True)
        for key,pd in (("source",0),("destination",1)):
            self.r[key]=dict(owner=7,generation=2,base=0x2000+pd*0x10000,pd=pd,offset=64,allocation_bytes=4224)
        pattern=bytes(range(256))*16
        src=b"A"*64+pattern+b"B"*64
        self.b=dict(source_before=src,source_after=src,destination_before=b"C"*4224,
                    destination_after=b"C"*64+pattern+b"C"*64)
        self.log="[1.000001] kunlun: [INFO] [xpu_0] P2P direct ok src=0x2040 dst=0x12040 sz=0x1000 cycles=42"
    def test_match(self):
        self.assertEqual(match_copy(self.r,[self.log],self.b)["elapsed_ns"],3000)
    def test_incomplete(self):
        for logs in ([],[self.log,self.log],[self.log.replace("1.000001","2.000001")],
                     [self.log.replace("12040","12044")],[self.log.replace("1.000001","1.0")],
                     [self.log.replace("direct ok","direct failed")]):
            with self.assertRaises(ValueError):match_copy(self.r,logs,self.b)
        for key in self.b:
            with self.assertRaises(ValueError):
                match_copy(self.r,[self.log],dict(self.b,**{key:b"X"*4224}))
        for change in (dict(stub=1),dict(direct=0),dict(synchronized=False),dict(clock="unknown"),
                       dict(owner=0),dict(destination=dict(self.r["destination"],generation=0))):
            with self.assertRaises(ValueError):match_copy(dict(self.r,**change),[self.log],self.b)

if __name__=="__main__":unittest.main()
