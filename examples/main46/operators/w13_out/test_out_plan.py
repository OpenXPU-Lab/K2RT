# SPDX-License-Identifier: Apache-2.0
"""Exercise both PDs and both state directions using the existing Native17 mock."""
import json
from pathlib import Path
from types import SimpleNamespace

import gdn_middle
import out_plan
import plan
import w13ew
from test_plan import check


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    inventory = Path(plan.__file__).with_name("geometry.json")
    layers = json.loads(inventory.read_bytes())["layers"]
    changed = []
    total = launches = peak = 0
    for item in layers:
        original = plan.layer(item, gdn_middle)
        if item["output"]["format"] == "Q4_K":
            chosen = out_plan.layer(item, gdn_middle, w13_out=w13ew)
            assert not {"bp", "bh", "bw", "baux", "bq"}.intersection(chosen.sizes)
            assert original.bytes["weights"] - chosen.bytes["weights"] == 3538944
            assert original.bytes["state"] == chosen.bytes["state"]
            assert chosen.status_roles() == original.status_roles()
            assert check(original, 0, 0) == check(chosen, 0, 0) + 1
            changed.append(dict(layer=item["layer"], before=original.bytes, after=chosen.bytes))
            bad = SimpleNamespace(requires=lambda k, n: dict(out_plan.SIZES, meta=524288))
            try:
                out_plan.layer(item, gdn_middle, w13_out=bad)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid metadata size accepted")
        else:
            chosen = original
            try:
                out_plan.layer(item, gdn_middle, w13_out=w13ew)
            except ValueError:
                pass
            else:
                raise AssertionError("wrong output format accepted")
        counts = {check(chosen, pd, parity) for pd in (0, 1) for parity in (0, 1)}
        assert len(counts) == 1
        total += chosen.bytes["weights"]
        launches += counts.pop()
        peak = max(peak, chosen.bytes["scratch"])
    assert len(layers) == 30 and [r["layer"] for r in changed] == [2, 34, 38]
    assert (total, launches, peak) == (1013602816, 328, 4569088)
    print(json.dumps(dict(changes=changed, weight_bytes=total, max_scratch=peak,
                          launches=launches, waits=len(layers)), indent=2))


if __name__ == "__main__":
    main()
