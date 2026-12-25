# SPDX-License-Identifier: Apache-2.0
"""Additional one-owner accounting after validating the original graph receipt."""
import re


def reconcile(lines, *, expected_m1, expected_pp):
    """Compare ordinary registered projections to independently planned counts."""
    want = (expected_m1, expected_pp)
    if any(type(v) is not int or v < 0 for v in want) or sum(want) == 0:
        raise ValueError("empty or invalid plan")
    audit = [s.rstrip("\r\n") for s in lines
             if s.startswith(("K2RT_GRAPH56", "K2RT_PROJECT"))]
    if len(audit) != 2:
        raise ValueError("one close required")
    values = re.fullmatch(r"K2RT_PROJECT token_m1=([0-9]+) token_pp=([0-9]+) "
                          r"direct_m1=([0-9]+) direct_pp=([0-9]+) storage_union=([0-9]+)", audit[0])
    graph = re.fullmatch(r"K2RT_GRAPH56 graphs=[1-9][0-9]* ordinary_pp=([0-9]+) "
                         r"ordinary_m1=([0-9]+) .+ close=0", audit[1])
    if not values or not graph:
        raise ValueError("incomplete projection receipt")
    m1, pp, direct1, directp, flags = map(int, values.groups())
    if (m1, pp) != want or (pp+directp, m1+direct1) != tuple(map(int, graph.groups())):
        raise ValueError("projection count mismatch")
    # The union can include both wave bits from distinct valid registrations.
    if flags not in (1, 3, 5, 7):
        raise ValueError("storage flags")
    return dict(registered=want, direct=(direct1, directp), storage_union=flags)


if __name__ == "__main__":
    sample = ["K2RT_PROJECT token_m1=1 token_pp=2 direct_m1=4 direct_pp=8 storage_union=1",
              "K2RT_GRAPH56 graphs=1 ordinary_pp=10 ordinary_m1=5 prepared_pp=1 close=0"]
    def test(lines):
        return reconcile(lines, expected_m1=1, expected_pp=2)
    assert test(sample)["direct"] == (4, 8)
    for bad in [sample[::-1], sample*2, sample[1:], sample[:1],
                ["K2RT_PROJECT error reason=1 entered=1"] + sample,
                *["\n".join(sample).replace(x, y).splitlines() for x, y in (
                    ("close=0", "close=1"), ("pp=10", "pp=9"), ("m1=1", "m1=3"),
                    ("union=1", "union=0"), ("pp=8", "pp=9"))]]:
        try:
            test(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("projection accounting: one synthetic close and ten rejections")
