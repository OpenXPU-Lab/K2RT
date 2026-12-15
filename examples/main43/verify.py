# SPDX-License-Identifier: Apache-2.0
"""Recompute the published rates and accounting. No accelerator or private logs required."""
from pathlib import Path
import json
import math

def verify(runs):
    if not __debug__:
        raise RuntimeError("checks require assertions")
    for key, count in (("m42e", 11), ("m43a", 7), ("m43b", 7), ("m43c", 15)):
        run = runs[key]
        cases = run["cases"]
        assert len(cases) == count
        assert run["waits"] == 4 * run["top8_rows"]
        assert len(run["queues"]) == 2 and all(len(q) == 8 and min(q) >= 0 for q in run["queues"])
        assert sum(map(sum, run["queues"])) == run["submissions"]
        assert run["hot_d2h"] == 60736 * run["top8_rows"]
        assert (run["hot_h2d"] - 8256 * run["top8_rows"]) % 16384 == 0
        assert run["hot_h2d"] >= 8256 * run["top8_rows"]
        if key in ("m43b", "m43c"):
            assert run["submissions"] == 36 * run["top8_rows"]
            assert run["startup_h2d"] == [n * 256 * (1196032 + 598016) + 199808 for n in (6, 11)]
        if key == "m43a":
            assert sum(run["startup_h2d"]) == 17 * 346030080 + 399616
            assert sum(runs["m42e"]["startup_h2d"]) - sum(run["startup_h2d"]) == 8140485120
        for name, group in run["groups"].items():
            prefixes = {"shared": ("steady/", "multi/", "ladder/"), "short": ("steady/", "multi/"),
                        "all": ("",), "sustain": ("sustain/",), "steady": ("steady/",)}[name]
            rows = [v for k, v in cases.items() if k.startswith(prefixes)]
            assert len(rows) == group["requests"]
            for metric, field in (("pp", "computed_prompt_tokens"), ("pp_ms", "prefill_ms"),
                                  ("tg", "tpot_intervals"), ("tg_ms", "decode_ms"),
                                  ("wall_ms", "wall_ms"), ("sampled", "sampled_tokens")):
                assert abs(group[metric] - sum(v[field] for v in rows)) <= 0.00051
            for rate in ("pp", "tg"):
                assert group[rate + "_s"] == round(group[rate] * 1000 / group[rate + "_ms"], 4)
            assert group["tpot_ms"] == round(group["tg_ms"] / group["tg"], 3)
            ttft = sorted(v["ttft_ms"] for v in rows)
            assert group["ttft_ms"] == [round(ttft[math.ceil(p * len(rows)) - 1], 3) for p in (.5, .95)]
        for case, row in cases.items():
            if case.startswith("sustain/"):
                assert row["sampled_tokens"] == int(case.rsplit("-", 1)[1])
                assert row["acceptance"] == "passed"
            else:
                base = runs["m42e"]["cases"][case]
                for k in ("computed_prompt_tokens", "reused_prompt_tokens", "sampled_sha256"):
                    assert base[k] == row[k]
    assert runs["m43a"]["trace_sha256"] is not None
    assert runs["m43a"]["trace_sha256"] == runs["m43b"]["trace_sha256"]
    assert runs["m43a"]["top8_rows"] == runs["m43b"]["top8_rows"] == 5413
    assert runs["m43c"]["groups"]["shared"]["sampled"] == 214

if __name__ == "__main__":
    verify(json.loads(Path(__file__).with_name("results.json").read_bytes()))
    pairs = json.loads(Path(__file__).with_name("prefix.json").read_bytes())
    for n in (128, 512, 2048):
        pair = pairs[str(n)]
        summary = pair["summary"]
        assert summary["reused"] == [0, 0, n - 32]
        assert n - 32 <= summary["lcp"] < n
        assert pair["cold"]["prompt_n"] == n and pair["warm"]["prompt_n"] == 32
        assert pair["cold"]["sha256"] == pair["warm"]["sha256"]
        assert summary["token_parity"] and summary["text_parity"]
        assert summary["warm"] == summary["cold"] == {"exact": False, "ordered": n < 2048}
    assert pairs["2048"]["cold"]["stop"] == pairs["2048"]["warm"]["stop"] == "limit"
    assert pairs["2048"]["extended"]["stop"] == "eos"
    print("MAIN43 ledger verified")
