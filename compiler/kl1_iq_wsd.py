# SPDX-License-Identifier: Apache-2.0
"""Host oracle for MAIN43 IQ3_S Down panels. Provider supplies the original codebook."""
from hashlib import sha256
from struct import pack_into, unpack_from
from .portfolio import check

GRID_SHA = 'bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f'


def pack_down(raw, grid, *, k, n):
    """GGUF [n,k/256,110] -> W/S/D. No FP reconstruction of quantized weights."""
    check(type(k) is int and k > 0 and k % 256 == 0 and
          type(n) is int and n > 0 and n % 32 == 0, 'panel geometry')
    blocks = n*k//256
    check(type(raw) is bytes and len(raw) == 110*blocks, 'IQ3_S extent')
    check(type(grid) is bytes and sha256(grid).hexdigest() == GRID_SHA, 'IQ3_S grid')
    panel = bytearray(146*blocks)
    for i in range(blocks):
        p = 110*i
        row, b = divmod(i, k//256)
        tile = (row//32)*(k//256)+b
        lane = row % 32
        check(unpack_from('<H', raw, p)[0] & 0x7fff <= 0x53ff, 'D range')
        d = unpack_from('<e', raw, p)[0]
        pack_into('<e', panel, 144*blocks+64*tile+2*lane, d*1024)
        for g in range(8):
            group = 8*tile+g
            code = (raw[p+106+g//2] >> (4*(g%2))) & 15
            pack_into('<e', panel, 128*blocks+64*group+2*lane, 2*code+1)
            for j in range(8):
                a = 8*g+j
                idx = raw[p+2+a] + 256*((raw[p+66+g] >> j) & 1)
                sign = raw[p+74+a//2] >> (4*(a%2))
                for pair in range(2):
                    byte = 0
                    for half in range(2):
                        t = 2*pair+half
                        value = grid[4*idx+t]
                        if sign & (1 << t):
                            value = -value
                        byte |= ((value//2) & 15) << (4*half)
                    panel[512*group+64*j+32*pair+lane] = byte
    return bytes(panel)
