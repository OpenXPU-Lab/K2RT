# SPDX-License-Identifier: Apache-2.0
"""Review the independent three-request natural-greedy Stream16 comparison."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from compiler.portfolio import digest, pin
from examples.kl1_v04.archives import CALL_HASHES, REFERENCE, VOCAB, WEIGHTS
from examples.kl1_v04.check_logits import capture, compare_output, read_reference, require


RECORD = Path(__file__).with_name("stream16_greedy.json")
REQUESTS, PROMPT, DECODE = 3, 28, 5
STEPS = DECODE + 1
ARMS = ("sliced", "reuse")


def throughput(requests):
    decode_ns = sum(row["decode_ns"] for row in requests)
    request_ns = sum(row["request_wall_ns"] for row in requests)
    decode = sum(row["decode_tokens"] for row in requests)
    generated = sum(row["generated_tokens"] for row in requests)
    return dict(decode_tokens=decode, generated_tokens=generated, decode_application_ns=decode_ns,
                request_wall_ns=request_ns, decode_tokens_per_s=decode * 1e9 / decode_ns,
                end_to_end_tokens_per_s=generated * 1e9 / request_ns,
                first_token_median_ns=median(row["ready_ns"][0] for row in requests))


def validate(record, archives=None):
    require(record["schema"] == "k2rt.stream16.greedy.v1" and record["weights_sha256"] == WEIGHTS
            and record["reference_sha256"] == REFERENCE and record["prompt_tokens"] == PROMPT
            and set(record["arms"]) == set(ARMS) and len(record["comparisons"]) == REQUESTS * STEPS,
            "natural-greedy capture scope")
    arms = record["arms"]
    control, reuse = (arms[arm] for arm in ARMS)
    require(all(pin(arm[key]) for arm in arms.values() for key in ("native_sha256", "receipt_sha256", "manifest_sha256",
                                                                  "hardware_sha256", "capture_index_sha256"))
            and control["native_sha256"] == reuse["native_sha256"] and control["receipt_sha256"] != reuse["receipt_sha256"]
            and control["hardware_sha256"] == reuse["hardware_sha256"],
            "natural-greedy arms must share the provider and have distinct receipts")
    if archives is not None:
        ref, left_dir, right_dir = archives
        ref = read_reference(ref)
        names = {f"model-{repeat:02}-{step:02}.npz" for repeat in range(REQUESTS) for step in range(STEPS)}
        require({f.name for f in left_dir.glob("model-*.npz")} == names == {f.name for f in right_dir.glob("model-*.npz")},
                "natural-greedy raw readback inventory")
    for index, row in enumerate(record["comparisons"]):
        repeat, step = divmod(index, STEPS)
        require((row["repeat"], row["step"]) == (repeat, step) and row["logit_words"] == VOCAB
                and row["fp64"]["archive_sha256"] == CALL_HASHES[step] and row["fp64"]["top1"]
                and row["fp64"]["ordered_top5"] and 0 <= row["fp64"]["rel_l2"] <= .001
                and row["control"]["bitwise"] and row["control"]["different_fp32_words"] == 0
                and row["control"]["logits_sha256"] == row["logits_sha256"], "natural-greedy numerical gate")
        if archives is not None:
            name = f"model-{repeat:02}-{step:02}.npz"
            left, right = capture(left_dir / name), capture(right_dir / name)
            measured = compare_output(right, left, ref[step])
            require(row["sliced_archive_sha256"] == left["archive_sha256"] and all(row[key] == value for key, value in measured.items()),
                    "natural-greedy original logits changed")
    results = {}
    for recipe, row in arms.items():
        pin_field = "archive_sha256" if recipe == "reuse" else "sliced_archive_sha256"
        capture_index = {f"output/model-{item['repeat']:02}-{item['step']:02}.npz": item[pin_field]
                         for item in record["comparisons"]}
        require(digest(capture_index) == row["capture_index_sha256"], "natural-greedy archive index identity")
        requests, calls = row["requests"], row["calls"]
        require(len(requests) == REQUESTS and len(calls) == REQUESTS * STEPS
                and len(row["command_binding"]["commands"]) == STEPS
                and all(map(pin, row["command_binding"]["commands"])), "natural-greedy command or call inventory")
        total = [0, 0]
        for repeat, request in enumerate(requests):
            group = calls[repeat * STEPS:(repeat + 1) * STEPS]
            require(request["decode_tokens"] == DECODE and request["generated_tokens"] == STEPS
                    and len(request["ready_ns"]) == STEPS and sorted(request["ready_ns"]) == request["ready_ns"]
                    and request["prefill_ns"] == group[0]["application_ns"]
                    and request["decode_ns"] == sum(call["application_ns"] for call in group[1:])
                    and request["request_wall_ns"] >= request["ready_ns"][-1] > 0, "natural-greedy throughput scope")
            for step, call in enumerate(group):
                require((call["repeat"], call["step"]) == (repeat, step)
                        and 0 < call["submit_wait_ns"] <= call["application_ns"], "natural-greedy call timing")
                total[:] = [previous + count for previous, count in zip(total, call["dispatch"], strict=True)]
        require(total == row["physical_tasks"], "natural-greedy physical task totals")
        results[recipe] = throughput(requests)
        require(results[recipe] == row["throughput"], "natural-greedy aggregate rates")
    return dict(complete_fp32_words=len(record["comparisons"]) * VOCAB, all_bitwise=True,
                worst_fp64_rel_l2=max(row["fp64"]["rel_l2"] for row in record["comparisons"]), arms=results)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record", type=Path, default=RECORD)
    cli.add_argument("--readback", type=Path, nargs=3, metavar=("REFERENCE", "SLICED", "REUSE"))
    args = cli.parse_args()
    print(json.dumps(validate(json.loads(args.record.read_bytes()), args.readback), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
