#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise coverage and cross-run joins without a device or model files."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from k2rt_quality.rollback import read, graph, components as check, ROLLBACK
scores = read("components.json")
tails = read("aligned.json")


def reject(run, source, path, bad):
    value = deepcopy(source)
    leaf = value
    for key in path[:-1]:
        leaf = leaf[key]
    leaf[path[-1]] = bad
    try:
        run(value)
    except ValueError:
        return 1
    raise AssertionError(path)


def test():
    count = 0
    check(scores)
    for path, fault in [
        (["admission", 0, "physical"], [1, 1, 0]),
        (["admission", 7, "result", "v_abs16"], 1),
        (["admission", 13, "result", "k_abs16"], 0),
        (["inspection", 0, "arms", 0, "result", "dirty"], 1),
        (["inspection", 1, "arms", 3, "y"], "a"*64),
        (["inspection", 3, "arms", 1, "physical"], [6, 0, 0]),
        (["inspection", 5, "changed_words"], 0),
    ]:
        count += reject(check, scores, path, fault)
    for tag, tail in tails.items():
        src = read(f"rollback-{tag}.json")

        def run(doc):
            return graph(tag, doc, tail)

        run(src)
        for path, fault in [
            (["input_sha"], ""),
            (["model"], "a"*64),
            (["library"], "b"*64),
            (["deploy"], True),
            (["kv", "launch_delta"], -1),
            (["kv", "contexts", 0, 0], 0),
            (["kv", "coverage", "calls"], 1),
            (["device", "0", "strict"], True),
            (["device", "1", "logits"], "0"*64),
            (["ablation", "full", "pairs", 1, "changed_f32_words"], 0),
            (["ablation", "both", "positions", ROLLBACK[1], 0, "kl"], 0.1),
            (["ablation", "both", "trace_sha", "replay-identical"], "b"*64),
            (["counts", "both", "calls"], 0),
            (["counts", "k", "v_trim"], 1),
            (["counts", "v", "visible"], 0),
            (["before", 0, "mask_changed"], True),
            (["after", 2, "k", "visible_words"], 1),
            (["after", 3, "v", "test", "source_to_store_words"], 1),
            (["after", 4, "fa_y_changed_words"], 2),
        ]:
            count += reject(run, src, path, fault)
        try:
            graph(tag, src, "a"*64)
        except ValueError:
            count += 1
        else:
            raise AssertionError("compared the prefill slot")
    return len(tails), count


class Rollback(unittest.TestCase):
    def test_closed(self):
        self.assertEqual(check(scores), [790490, 790528])
        self.assertEqual(test(), (3, 67))


if __name__ == "__main__":
    unittest.main()
