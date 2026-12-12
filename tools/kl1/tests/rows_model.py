"""Full split through exact scalar reference, compiled row transport and both product APIs."""
import csv
import ctypes as ct
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import sys
from zipfile import ZipFile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rows16 import compact
from oracle import unpack,reference

def main(mock, runner, dataset, result):
    assert mock.name=="libxpurt.so.1" and mock.is_file()
    assert sha256(dataset.read_bytes()).hexdigest()=="0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
    with ZipFile(dataset) as z:
        rows=[list(map(int,row)) for row in csv.reader(io.StringIO(z.read("optdigits.tes").decode("ascii")))]
    assert len(rows)==1797 and all(len(row)==65 for row in rows)
    directory=Path(__file__).resolve().parents[3]/"examples/digits/fixture/test-0000"
    w1,shifts,w2=[(directory/name).read_bytes() for name in ("w1.bin","shifts.bin","w2.bin")]
    cpu=ct.CDLL(str(mock.resolve()))
    for op in (cpu.q1,cpu.q2):
        op.argtypes=[ct.c_void_p]*3
        op.restype=None
    api=ct.CDLL(str(runner.resolve())).k2rt_kl1_run_one
    api.argtypes=[ct.c_int32]+[ct.c_void_p]*5
    api.restype=ct.c_int32
    gold,hidden,raw1,raw2=sha256(),sha256(),sha256(),sha256()
    route_hash=[sha256(),sha256()]
    right=0
    a,b=unpack(w1),unpack(w2)
    h,y=ct.create_string_buffer(1024),ct.create_string_buffer(1024)
    actual=ct.create_string_buffer(128)
    for i,row in enumerate(rows):
        x=bytes(row[:64])
        ht,yt=reference(row[:64],a,shifts,b)
        hidden.update(ht);gold.update(yt)
        ct.memset(h,0xa5,1024);ct.memset(y,0x5a,1024)
        cpu.q1(x,w1+shifts,h)
        cpu.q2(h,w2,y)
        assert compact(h.raw,4)==ht and compact(y.raw,8)==yt, i
        raw1.update(h.raw);raw2.update(y.raw)
        for hal in range(2):
            ct.memset(actual,0x5a,128)
            assert not api(hal,x,w1,shifts,w2,actual) and actual.raw==yt,(i,hal)
            route_hash[hal].update(actual.raw)
        logits=struct.unpack("<32i",yt)
        right+=max(range(10),key=logits.__getitem__)==row[64]
    assert right==1623 and gold.hexdigest()=="4429fc20ba90321a18799d543201f09c7d334e0fde18f5b58e5be0ee8d8eaf93"
    summary=dict(device=False,backend="CPU transport + LLVM arithmetic, test-only XRE",count=len(rows),correct=right,
                 intermediate_i8=64*len(rows),logits_i32=32*len(rows),tmp=hidden.hexdigest(),
                 score=gold.hexdigest(),physical_tmp=raw1.hexdigest(),physical_y=raw2.hexdigest(),
                 native=route_hash[0].hexdigest(),hal=route_hash[1].hexdigest(),
                 product_sha256=sha256(runner.read_bytes()).hexdigest(),mock_sha256=sha256(mock.read_bytes()).hexdigest())
    result.write_text(json.dumps(summary,indent=2)+"\n")
    print("PASS",summary)
if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
