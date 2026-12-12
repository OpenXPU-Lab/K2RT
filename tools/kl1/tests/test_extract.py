import struct
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extract_image import image

class Extract(unittest.TestCase):
    @staticmethod
    def elf():
        header=bytearray(52);header[:7]=b"\x7fELF\x01\x01\x01"
        struct.pack_into("<HHI",header,16,2,254,1)
        struct.pack_into("<I",header,32,52)
        struct.pack_into("<HHHHHH",header,40,52,0,0,40,3,1)
        names=b"\0.shstrtab\0KERNEL\0"
        table=bytes(40)+struct.pack("<10I",1,3,0,0,172,len(names),0,0,1,0)
        table+=struct.pack("<10I",11,1,6,0,172+len(names),4,0,0,4,0)
        return bytearray(header+table+names+b"abcd")
    def test_exact(self):
        self.assertEqual(image(self.elf()),b"abcd")
    def test_wrong_or_truncated(self):
        for offset,value in [(18,0),(44,1),(52+2*40+8,7),(52+2*40+20,128)]:
            data=self.elf();data[offset]=value
            with self.assertRaises(ValueError):image(data)
        with self.assertRaises(ValueError):image(b"bad")
if __name__=="__main__":unittest.main()

