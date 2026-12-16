# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys

joint, wide, out = map(Path, sys.argv[1:])
base, ref = joint.read_text(), wide.read_text()

def splice(start, end):
    global base
    base = base[:base.index(start)] + ref[ref.index(start):ref.index(end)] + base[base.index(end):]

splice("    tiles = parse(", "    check([(l, int(l >= 22))")
splice("    idx = 0", "    heads =")
base = base.replace("def account(log, delta, layers):", "def account(log, delta, layers, *, legacy=False):")
base = base.replace("    tiles = parse(", """    if legacy:
        check('K54 bind' not in log and ' g32=' not in log, 'legacy logs only')
        log = re.sub(r'(^K46 (?:batch|routes) layer=[^\\n]*? g16=\\d+)(?= |\\r?\\n|\\Z)',
                     r'\\1 g32=0', log, flags=re.M)
    binds = [tuple(map(int, m.groups())) for m in re.finditer(
        r'^K54 bind pd=([01]) images=3 bytes=18240 ns=(\\d+)\\r?$', log, re.M)]
    check(len(binds) == log.count('K54 bind '), 'K54 bind ')
    bind_positions = [m.start() for m in re.finditer(re.escape('K54 bind '), log)]
    batch_positions = [m.start() for m in re.finditer(re.escape('K46 batch layer='), log)]
    first_wide = {}
    tiles = parse(""")
base = base.replace(" g32=(\\d+)')", " g32=(\\d+)(?= |\\r?\\n|\\Z)')")
base = base.replace("            offset += n", """            if g32:
                first_wide.setdefault(pd, batch_positions[idx])
            offset += n""")
base = base.replace("    heads = log.count", """    check(len(set(pd for pd, _ in binds)) == len(binds), 'duplicate bind')
    check(set(pd for pd, _ in binds) == first_wide.keys(), 'bind domains')
    check(all(pos < first_wide[pd] for (pd, _), pos in zip(binds, bind_positions)), 'late bind')
    check(len(binds) == log.count('K54 bind'), 'malformed bind')
    binding_bytes = 18240 * len(binds)
    heads = log.count""")
base = base.replace("m16=sum(t[8] for t in tiles),", """m16=sum(t[8] for t in tiles), m32=sum(t[9] for t in tiles),
                lazy_bind=dict(domains=[pd for pd, _ in binds], ns_by_pd=dict(binds),
                               code_h2d_bytes=binding_bytes, code_d2h_bytes=binding_bytes),""")
out.write_text(base, encoding="utf-8", newline="\n")



