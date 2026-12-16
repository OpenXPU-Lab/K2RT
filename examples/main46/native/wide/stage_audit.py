# SPDX-License-Identifier: Apache-2.0
"""Derive an optional graph counter and standalone head+MoE auditor from MAIN46."""
from pathlib import Path
from hashlib import sha256
import sys

def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)

def stage(src, out):
    def read(name, digest):
        b = (src/name).read_bytes().replace(b'\r\n', b'\n')
        if sha256(b).hexdigest() != digest:
            raise ValueError(name)
        return b.decode()
    g = read('graph/apply46.py', '991dc1846d55b48415ef619717c90b02f7256093f4d8bfc8e7246d75b5b53c4b')
    a = read('audit_rows.py', '4775e03255a9d86bbb17c8f32620bfd9ec83648c98d0a3507dbdfe24802f92e8')
    g = once(g, 'uint32_t groups = 0;', 'uint32_t g4 = 0, g8 = 0, g16 = 0;')
    g = once(g, 'row % 8 == 0', 'row % 16 == 0')
    g = once(g, 'groups += (++frequencies[id] % 4 == 0);', '''++frequencies[id];
            }
            if (row % 16 == 15 || row + 1 == rows) {
                for (const auto hits : frequencies) {
                    g16 += hits / 16;
                    g8 += (hits % 16) / 8;
                    g4 += (hits % 8) / 4;
                }''')
    g = once(g, r'groups=%u\n", layer, static_cast<long long>(rows), groups);',
             r'groups=%u g4=%u g8=%u g16=%u\n", layer, static_cast<long long>(rows), g4+g8+g16, g4, g8, g16);')
    a = once(a, r'first=(\d+) ns=', r'first=(\d+) g4=(\d+) g8=(\d+) g16=(\d+) ns=')
    a = once(a, r"rows=(\d+) groups=(\d+)'", r"rows=(\d+) groups=(\d+) g4=(\d+) g8=(\d+) g16=(\d+)'")
    a = once(a, 'for l, r, _ in routes', 'for l, r, *_ in routes')
    a = once(a, 'for l, r, g in routes:', '''for l, r, g, c4, c8, c16 in routes:
        check(c4+c8+c16 == g, 'graph widths')''')
    a = once(a, 'range(0, r, 8)', 'range(0, r, 16)')
    a = once(a, 'issued, first, ns,', 'issued, first, g4, g8, g16, ns,')
    a = once(a, 'min(8, r-offset)', 'min(16, r-offset)')
    a = once(a, "check(groups <= 8*(n//4) and issued == 36*n-8*groups, 'dispatch')",
             """check(groups == g4+g8+g16 and 4*g4+8*g8+16*g16 <= 8*n, 'slots')
            check(g4 <= 8*(n//4) and g8 <= 8*(n//8) and g16 <= 8*(n//16), 'width')
            check(issued == 36*n-8*g4-20*g8-44*g16, 'dispatch')
            c4, c8, c16 = c4-g4, c8-g8, c16-g16""")
    a = once(a, "check(left == 0,", "check(left == c4 == c8 == c16 == 0,")
    a = once(a, 'm4=sum(t[3] for t in tiles),', '''m4=sum(t[6] for t in tiles),
                m8=sum(t[7] for t in tiles), m16=sum(t[8] for t in tiles),''')
    out.mkdir()
    (out/'graph').mkdir()
    for name, text in [('graph/apply46.py', g), ('audit_rows.py', a)]:
        data = text.encode()
        compile(text, name, 'exec')
        (out/name).write_bytes(data)
        print(name, sha256(data).hexdigest())

if __name__ == '__main__':
    stage(*map(Path, sys.argv[1:]))
