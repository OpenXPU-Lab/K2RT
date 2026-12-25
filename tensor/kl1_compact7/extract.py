"""Extract repeatable original Q8_0 ranges directly from the local production GGUF."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import mmap
from pathlib import Path
from struct import calcsize, unpack_from


SCALARS = dict(enumerate(('B', 'b', 'H', 'h', 'I', 'i', 'f', '?')))
SCALARS.update({10: 'Q', 11: 'q', 12: 'd'})
FIXTURES = {'128x128': (128, 128, 'blk.0.attn_q.weight'),
            '2048x2048': (2048, 2048, 'blk.0.attn_output.weight'),
            '6144x2048': (6144, 2048, 'blk.0.ffn_gate.weight')}


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def number(self, fmt):
        value, = unpack_from('<' + fmt, self.data, self.pos)
        self.pos += calcsize('<' + fmt)
        return value

    def string(self, read=True):
        length = self.number('Q')
        start = self.pos
        self.pos += length
        return self.data[start:self.pos].decode() if read else None

    def value(self, tag):
        if tag == 8:
            return self.string(False)
        if tag == 9:
            item, count = self.number('I'), self.number('Q')
            if item == 8:
                for _ in range(count):
                    self.string(False)
            else:
                self.pos += count * calcsize('<' + SCALARS[item])
            return None
        return self.number(SCALARS[tag])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('gguf', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with args.gguf.open('rb') as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        r = Reader(data)
        if r.number('4s') != b'GGUF' or r.number('I') != 3:
            raise ValueError('expected a GGUF v3 file')
        tensors, metadata = r.number('Q'), r.number('Q')
        alignment = 32
        for _ in range(metadata):
            key, value = r.string(), r.value(r.number('I'))
            if key == 'general.alignment':
                alignment = value
        entries = {}
        for _ in range(tensors):
            name = r.string()
            shape = tuple(r.number('Q') for _ in range(r.number('I')))
            entries[name] = (shape, r.number('I'), r.number('Q'))
        data_start = (r.pos + alignment - 1) // alignment * alignment
        result = {}
        for label, (n, k, name) in FIXTURES.items():
            (width, rows), kind, offset = entries[name]
            if kind != 8 or n > rows or k > width or k % 32 or width % 32:
                raise ValueError((name, width, rows, kind, n, k))
            offset += data_start
            pitch, take = width // 32 * 34, k // 32 * 34
            raw = b''.join(data[offset + row * pitch:offset + row * pitch + take] for row in range(n))
            if len(raw) != n * take:
                raise ValueError(f'truncated {name}')
            (args.out / (label + '.q8')).write_bytes(raw)
            result[label] = dict(model=args.gguf.name, model_bytes=len(data), name=name,
                                 tensor_shape_nk=[rows, width], tensor_offset=offset,
                                 slice_shape_nk=[n, k], bytes=len(raw), sha256=sha256(raw).hexdigest())
        (args.out / 'fixtures.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
