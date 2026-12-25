# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from runtime.moe.strata import events, stream_lines, stream_payload


CONFIG = dict(vocab_size=128, eos_ids=[2, 3], reuse_prefix=True, max_completion_tokens=3)


def wire(*events):
    for event in events:
        yield b": heartbeat\r\n"
        yield b"data: " + json.dumps(event).encode() + b"\r\n"
        yield b"\r\n"


def token(n, v):
    return dict(tokens_evaluated=3, tokens_predicted=n, tokens=[v], stop=False)


def final(ids, reason="eos"):
    return dict(tokens_evaluated=3, tokens_predicted=len(ids), tokens=ids, stop=True,
                stop_type=reason, truncated=False,
                timings=dict(prompt_ms=1.25, predicted_ms=8, cache_n=2))


class Strata(unittest.TestCase):
    def setUp(self):
        self.payload = stream_payload("GEN 2 penalty_repeat=1.2 seed=7 5,6,7", 5, CONFIG)

    def test_mapping_and_limits(self):
        self.assertEqual(self.payload, dict(prompt=[5,6,7], n_predict=2, stream=True,
                         return_tokens=True, cache_prompt=True, temperature=0, top_p=1,
                         top_k=0, min_p=0, repeat_penalty=1.2, frequency_penalty=0,
                         presence_penalty=0, seed=7, return_progress=False))
        for bad in ("GEN 2", "QUIT 1 1", "GEN 0 1", "GEN 4 1", "GEN 3 1,2,3",
                    "GEN 1 128", "GEN 1 -1", "GEN 1 temperature=nan 4", "GEN 1 x=1 4"):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                stream_payload(bad, 5, CONFIG)

    def test_ledger_and_cache_accounting(self):
        for last, reason, finish in ((2, "eos", "stop"), (7, "limit", "length")):
            records = wire(token(1, 5), token(2, last), final([5,last], reason))
            self.assertEqual(list(stream_lines(records, self.payload, CONFIG)),
                             ["T 5", f"T {last}", f"DONE 2 3 1.250 8.000 {finish} 0 0 2 0 0"])

    def test_no_terminal_token_or_done_on_mismatch(self):
        end = final([5, 3])
        for tail in ((), (token(3, 6),), (end, end), (dict(end, truncated=True),),
                     (dict(end, tokens=[5, 2]),), (dict(end, tokens_evaluated=2),),
                     (dict(end, stop_type="limit"),), (dict(end, tokens_predicted=True),),
                     (dict(end, timings=dict(end["timings"], cache_n=4)),),
                     (dict(end, timings=dict(end["timings"], predicted_ms=float("inf"))),)):
            output = stream_lines(wire(token(1, 5), token(2, 3), *tail), self.payload, CONFIG)
            self.assertEqual(next(output), "T 5")
            with self.assertRaises(ValueError):
                next(output)

    def test_stream_errors(self):
        for records in (wire(token(2,5)), wire(token(1,True)), wire(token(1,128)),
                        wire({"error":"stopped"}), [b"data: {}\n"], [b"event: token\n"]):
            with self.assertRaises(ValueError):
                next(stream_lines(records, self.payload, CONFIG))
        self.assertEqual(list(events([b'data: {"tokens":\n', b"data: [1]}\n", b"\n"])),
                         [dict(tokens=[1])])
