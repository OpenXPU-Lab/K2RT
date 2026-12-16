# SPDX-License-Identifier: Apache-2.0
"""Run with the W5 image directory and the new SIMD image directory."""
from pathlib import Path
import ctypes as c
from hashlib import sha256
from runtime.native import U64
from runtime.native17 import Native17, Image17
import json
import sys

from compiler.v04.commands import View
import binding46b as adapter
import gdn_middle
import plan
from test_fold46b import compare, rejected


class Owner(Native17):
    """Exercise the real Native17 registry. Stub only the final DSO call."""
    def __init__(self, pd):
        self.kernels = {}
        self.mixed = True
        self.session = None
        self.pd = pd
        self.calls = 0

    def call(self, name, session, pd, image, data, size, handle):
        assert session is None and pd == self.pd
        rec = c.cast(image, c.POINTER(Image17)).contents
        assert c.sizeof(rec) == 56 and len(rec.kinds) == 17
        role, = [k for k, spec in adapter.SPECS.items() if spec[0].encode() == rec.symbol]
        blob = c.string_at(data, size)
        assert rec.sha256 == sha256(blob).hexdigest().encode()
        _, engine, cores, pointers = adapter.SPECS[role]
        assert name == ('bind_sd' if engine == 'sdnn' else 'bind')
        assert (rec.clusters, rec.cores, rec.pc, rec.arg_count) == (4, cores, 0, pointers+2)
        assert not any(rec.kinds[rec.arg_count:])
        self.calls += 1
        c.cast(handle, c.POINTER(U64))[0] = self.calls


def main(w5_dir, simd_dir):
    if not __debug__:
        raise RuntimeError("assertions required")
    owners = [Owner(0), Owner(1)]
    inventory = json.loads(Path(plan.__file__).with_name('geometry.json').read_bytes())['layers']
    count = ends = launches = 0
    tested = set()
    for item in inventory:
        p = adapter.select(item, gdn_middle)
        original = plan.layer(item, gdn_middle)
        for pd in (0, 1):
            for parity in (0, 1):
                compare(original, p, pd, parity)
                count += 1
                arenas = {k:View(pd, i, 256, n) for i, (k,n) in enumerate(p.bytes.items(), 1)}
                caps = {(pd,v.allocation):v.size+512 for v in arenas.values()}
                commands = p.commands(p.views(arenas, parity), caps, pd)
                for cmd in commands[:-1]:
                    ker = cmd.kernel
                    if not ker.signature.layout:
                        continue
                    role = ker.signature.layout[0]
                    if role not in adapter.SPECS:
                        continue
                    if ker.symbol == adapter.fold46b.SYMBOL:
                        tested.add((item["layer"], cmd.arguments[-2]))
                    owner = owners[pd]
                    if (pd, ker.symbol) in owner.kernels:
                        continue
                    directory = simd_dir if role == adapter.fold46b.ROLE else w5_dir
                    blob = (directory/(role+'.bin')).read_bytes()
                    elf = (directory/(role+'.elf')).read_bytes()
                    wrong = blob[:-1]+bytes((blob[-1]^1,))
                    rejected(lambda: adapter.bind(owner,pd,ker,wrong,elf))
                    rejected(lambda: adapter.bind(owner,pd,ker,blob,elf[:-1]))
                    rejected(lambda: adapter.bind(owner,2,ker,blob,elf))
                    bound = adapter.bind(owner,pd,ker,blob,elf)
                    assert adapter.bind(owner,pd,ker,blob,elf) is bound
        ends += p.projection.formats.count('Q5_K')
        launches += len(commands)-1
    assert [o.calls for o in owners] == [3,3]
    assert [len(o.kernels) for o in owners] == [3,3]
    assert count == 120 and len(tested) == ends == 30 and launches == 331
    print('PASS 120 plans, 30 substitutions, 6 owner bindings, 331 launches and 30 waits per inventory')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
