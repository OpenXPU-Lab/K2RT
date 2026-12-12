import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
from catalog import catalog


def string(b):
    return struct.pack("<Q",len(b))+b


def fixture():
    model=string(b"general.name")+struct.pack("<I",8)+string(b"example")
    # Vocabulary strings are omitted; the parser must skip each declared length.
    vocab=string(b"tokenizer.ggml.tokens")+struct.pack("<IIQ",9,8,2)+string(b"a")+string(b"b")
    row=string(b"output.weight")+struct.pack("<IQQIQ",2,128,2,143,0)
    head=b"GGUF"+struct.pack("<IQQ",3,1,2)+model+vocab+row
    return head+bytes((-len(head))%32)


class CatalogTest(unittest.TestCase):
    def test_header_and_payload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.gguf"
            header=fixture()
            for payload in (b"\0"*56,b"\xff"*56):
                p.write_bytes(header+payload)
                c=catalog(p)
                self.assertEqual(c["header_sha256"],hashlib.sha256(header).hexdigest())
                self.assertEqual(c["fields"],{"general.name":"example"})
                self.assertEqual(c["directory"],[dict(name="output.weight",shape=[128,2],type_id=143,offset=0)])
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.gguf"
            head=fixture()
            for b in (head[:4],head[:32],head.replace(b"GGUF",b"GGML"),
                      head.replace(struct.pack("<IQQ",3,1,2),struct.pack("<IQQ",3,50001,2)),
                      head.replace(b"output.weight"+struct.pack("<I",2),b"output.weight"+struct.pack("<I",5))):
                p.write_bytes(b)
                with self.assertRaises(ValueError): catalog(p)


if __name__=="__main__": unittest.main()
