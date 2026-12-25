# SPDX-License-Identifier: Apache-2.0
import re
import struct
import unittest
from pathlib import Path
from random import Random
from compiler.kl1_iq_mixed import inspect_blocks, weights
from compiler.kl1_iq_wsd import pack_down


def codebook():
    path = Path(__file__).resolve().parents[1]/'native/kl1/iq/host/wsd43.cpp'
    src = path.read_text(encoding='utf8').split('grid[512] = {')[1].split('};')[0]
    words = [int(s, 16) for s in re.findall('0x[0-9a-f]+', src)]
    return bytes(1+2*((word >> shift) & 15) for word in words for shift in (0,4,8,12))


class Mixed(unittest.TestCase):
    def test_roundtrip(self):
        grid = codebook()
        lookup = {tuple(grid[i:i+4]): i//4 for i in range(0,len(grid),4)}
        rng = Random(73)
        # Two K blocks, two N tiles. Exercise every index, mask, scale and signed D edge.
        raw = bytearray(rng.randbytes(128*110))
        for i in range(128):
            p = 110*i
            struct.pack_into('<H', raw, p, (0,1,1023,1024,0x53ff,0x8000,0x8001,0xd3ff)[i%8])
            for a in range(64):
                raw[p+2+a] = (64*i+a)%256
            raw[p+66:p+74] = bytes([255 if i%8>=4 else 0])*8
            raw[p+74:p+106] = bytes((i*32+a)%256 for a in range(32))
            raw[p+106:p+110] = bytes([i%16*17])*4
        panel = pack_down(bytes(raw), grid, k=512, n=64)
        self.assertEqual(len(panel), 146*128)
        back = bytearray(len(raw))
        for tile in range(4):
            for lane in range(32):
                p = 110*((tile//2*32+lane)*2+tile%2)
                d, = struct.unpack_from('<e', panel, 144*128+tile*64+2*lane)
                struct.pack_into('<e', back, p, d/1024)
                for g in range(8):
                    group = tile*8+g
                    s, = struct.unpack_from('<e', panel, 128*128+64*group+2*lane)
                    self.assertIn(s, range(1,32,2))
                    back[p+106+g//2] |= (int(s)//2) << (4*(g%2))
                    values = []
                    for b in panel[group*512+lane:(group+1)*512:32]:
                        for q in (b%16,b//16):
                            v = 2*(q if q<8 else q-16)+1
                            a = len(values)
                            back[p+74+g*4+a//8] |= int(v<0) << (a%8)
                            values.append(abs(v))
                    for j in range(8):
                        idx = lookup[tuple(values[4*j:4*j+4])]
                        back[p+2+8*g+j] = idx%256
                        back[p+66+g] |= (idx//256) << j
        self.assertEqual(back, raw)

    def test_invalid_panel(self):
        grid = codebook()
        raw = bytes(32*110)
        for data, table in [(raw[:-1],grid),(raw,grid[::-1])]+[
                (raw[:-110]+struct.pack('<H',v)+bytes(108),grid)
                for v in (0x5400,0xd400,0x7c00,0xfe00)]:
            with self.assertRaises(ValueError):
                pack_down(data,table,k=256,n=32)

    def test_long(self):
        rng = Random(5)
        ids = tuple(e for _ in range(257) for e in rng.sample(range(41),8))
        spans = tuple((i,min(32,257-i)) for i in range(0,257,32))
        study = inspect_blocks(ids,spans,capacity=1<<30,experts=41,hidden=1024,intermediate=256)
        self.assertIsNone(study.price)
        self.assertFalse(study.dispatch)
        for i,w in enumerate(study.windows):
            flat = [(e,j) for e,group in w.jobs for j in group]
            self.assertEqual(sorted(j for e,j in flat),list(range(8*w.row,8*(w.row+w.rows))))
            for partial,(e,j) in enumerate(flat):
                slot = study.slots[j]
                self.assertEqual((slot.block,slot.local,slot.expert,slot.partial),
                                 (i,j-8*w.row,ids[j],partial))
        self.assertLess(study.adjacent_bytes,study.cold_bytes)

    def test_gaps_and_reuse(self):
        ids = tuple(e for i in range(8) for e in range(8*(i%2),8*(i%2)+8))
        unit = weights(2048,512).resident
        self.assertEqual(unit,1269760)
        study = inspect_blocks(ids,((0,8),),capacity=16*unit)
        w, = study.windows
        self.assertEqual(w.gather_ceiling,16)
        self.assertTrue(all(len(g)==1 for _,g in w.jobs))
        study = inspect_blocks(ids,((0,2),(2,1),(3,1),(4,4)),capacity=16*unit)
        self.assertEqual(study.adjacent_bytes,32*unit)
        self.assertEqual(study.full_union,16*unit)
        self.assertEqual(study.cold_bytes,48*unit)

    def test_invalid(self):
        ids = tuple(range(8))*4
        for bad in (ids[:-1],(True,)+ids[1:],(1,)+ids[1:],ids[:-1]+(256,)):
            with self.assertRaises(ValueError):
                inspect_blocks(bad,((0,4),),capacity=1<<30)
        for spans in ((),((0,3),),((0,2),(1,2)),((0,1),(2,2)),((0,True),),((0,5),)):
            with self.assertRaises(ValueError):
                inspect_blocks(ids,spans,capacity=1<<30)
        with self.assertRaises(ValueError):
            inspect_blocks(ids,((0,4),),capacity=8*1269760-1)


if __name__ == '__main__':
    unittest.main()
