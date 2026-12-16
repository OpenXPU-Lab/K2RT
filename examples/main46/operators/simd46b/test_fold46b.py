# SPDX-License-Identifier: Apache-2.0
"""Compare the W5 and segmented SIMD plans on every supported physical placement."""
from pathlib import Path
import json

from compiler.v04.commands import View
import fold46b as new
import gdn_middle
import plan
from test_plan import check


def compare(before, after, pd, parity):
    assert before.bytes == after.bytes and before.offsets == after.offsets
    assert before.status_roles() == after.status_roles()
    arenas = {k: View(pd, i, 256, n) for i, (k, n) in enumerate(before.bytes.items(), 1)}
    caps = {(pd, v.allocation): v.size + 512 for v in arenas.values()}
    v = before.views(arenas, parity)
    assert after.views(arenas, parity) == v
    a, b = (p.commands(v, caps, pd) for p in (before, after))
    assert len(a) == len(b) and a[-1] == b[-1]
    expected = {'qkvz' if i == 0 else 'y' for i, f in enumerate(before.projection.formats) if f == 'Q5_K'}
    for x, y in zip(a[:-1], b[:-1]):
        assert x.owner == y.owner and x.arguments == y.arguments
        for field in ('cluster_count', 'core_count', 'capabilities', 'pointer_alignment', 'kinds'):
            assert getattr(x.kernel, field) == getattr(y.kernel, field)
        if x.kernel.symbol != y.kernel.symbol:
            assert x.kernel.symbol == 'k2rt46_w8_q5_fold_m1' and y.kernel.symbol == new.SYMBOL
            key = 'qkvz' if x.arguments[-1] == 12288 else 'y'
            assert y.arguments[3] == v[key]
            expected.remove(key)
        else:
            assert x.kernel.signature == y.kernel.signature
    assert not expected
    assert check(after, pd, parity) == len(b) - 1


def rejected(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError('invalid input accepted')


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    inventory = Path(plan.__file__).with_name('geometry.json')
    entries = json.loads(inventory.read_bytes())['layers']
    layers = ends = 0
    for item in entries:
        base = plan.layer(item, gdn_middle)
        if 'Q5_K' not in base.projection.formats:
            rejected(lambda: new.layer(item, gdn_middle))
            continue
        p = new.layer(item, gdn_middle)
        assert p.projection.ARGS == base.projection.ARGS
        layers += 1
        ends += p.projection.formats.count('Q5_K')
        for pd in (0, 1):
            for parity in (0, 1):
                compare(base, p, pd, parity)
    assert ends == 30
    for (k, n), idx in new.SHAPES.items():
        keys = new.w5.ARGS[idx][:4]
        v = {name: View(0, i, 256, new.w5.SIZES[name]) for i, name in enumerate(keys, 1)}
        caps = {(0, x.allocation): x.size + 512 for x in v.values()}
        assert new.fold(v, caps, 0, k, n).kernel.symbol == new.SYMBOL
        rejected(lambda: new.fold(v, caps, 1, k, n))
        rejected(lambda: new.fold(v, caps, 0, k, n+32))
        rejected(lambda: new.fold(v, caps, 0, float(k), n))
        for name in keys:
            old = v[name]
            for sub in (View(0, old.allocation, 256, old.size-1),
                        View(0, old.allocation, 320, old.size),
                        View(1, old.allocation, 256, old.size)):
                rejected(lambda: new.fold({**v, name:sub}, caps, 0, k, n))
        conflict = {**v, keys[3]: View(0, 1, 256, 4*n)}
        rejected(lambda: new.fold(conflict, caps, 0, k, n))
    print(json.dumps(dict(layers=layers, projections=ends, plans=layers*4,
                          additional_hbm=0, additional_launches=0, additional_waits=0)))


if __name__ == '__main__':
    main()
