# SPDX-License-Identifier: Apache-2.0
"""Recompute stream16 component fixtures and verify anonymized device records."""

from argparse import ArgumentParser
from functools import lru_cache
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from struct import pack, unpack

from examples.kl1_v04.archives import CALL_HASHES, REFERENCE, VOCAB, WEIGHTS
from examples.kl1_v04.check_logits import capture, compare_output, read_reference
from examples.reuse13.flash14 import require
from examples.reuse13.flash15.__main__ import NO_ACTIVITY
from examples.reuse13.flash15.deep_fixture import reference
from examples.reuse13.flash15.deep_run import IMAGE_SHA256
from examples.reuse13.flash15.residual_probe import error
from examples.reuse13.stream16_run import ORDER, STREAM_PINS, digest, fixture
from compiler.portfolio import digest as seal, pin


RECORD = Path(__file__).with_name("stream16_evidence.json")
IMAGES = dict(IMAGE_SHA256, **STREAM_PINS)
NUMERIC_CONTRACT = "K32 Q8 weights, paired A8 per K slice, ordered FP32 slice reductions"


def plan_binding(plan, *, natural=False):
    """Bind the actual resident images and each submitted graph's device command digest."""
    require(plan["stage"] == "model" and plan["profile"] == "single-last" and plan["repetitions"] == (3 if natural else 1)
            and plan["fixed_input"] is (not natural) and plan["resident_images"] and plan["fanout"] == "fuse"
            and plan["weights_sha256"] == WEIGHTS and plan["reference_sha256"] == REFERENCE
            and plan["numerical_contract"] == NUMERIC_CONTRACT, "unexpected stream16 model lowering")
    commands = plan["submitted_command_sha256"]
    require(len(commands) == len(plan["calls"]) == len(CALL_HASHES) and all(map(pin, commands)),
            "invalid submitted model command digests")
    images = sorted((image["pd"], image["symbol"], plan["resident_engines"][image["symbol"]], image["sha256"])
                    for image in plan["images"])
    require(images and len({image[:2] for image in images}) == len(images) and all(pin(image[-1]) for image in images),
            "invalid bound model image catalog")
    return dict(commands=commands, images_sha256=seal(images), paired_plan_sha256=plan["paired"]["sha256"],
                allocations_sha256=seal(plan["allocations"]), weights_sha256=WEIGHTS, reference_sha256=REFERENCE)


@lru_cache(maxsize=48)
def component_oracle(k, n, mode):
    raw, model = fixture(k, n, mode)
    source = unpack(f"<{k}f", raw)
    exact, paired = reference(model, source, source)
    return pack(f"<{n}f", *paired), error(paired, exact)


def positive_integer(value):
    return type(value) is int and value > 0


def component(row, directory=None):
    m, k, n = row["shape"]
    pd, mode = row["pd"], row["mode"]
    require(m == 1 and pd in (0, 1) and row["synthetic_nonzero_positions_per_k32"] == 2,
            "stream16 component scope")
    require(all(positive_integer(row["arena_bytes"][arm]) for arm in set(ORDER)), "component arena extent")
    nx, nk = (n + 4095) // 4096, k // 1024
    launches = dict(sliced=nk * (1 + 2 * nx) + (nk - 1) * nx, stream=2)
    target, metrics = component_oracle(k, n, mode)
    arms = row["runs"]
    require(tuple(run["arm"] for run in arms) == ORDER, "component ABBA order")
    require(row["physical_tasks"] == [sum(launches[arm] for arm in ORDER) if i == pd else 0 for i in range(2)],
            "component device counters")
    for index, run in enumerate(arms):
        clocks, arm = run["counters"], run["arm"]
        require(positive_integer(run["elapsed_ns"]) and clocks["launches"] == clocks["launch_attempts"] == launches[arm]
                and clocks["waits"] == 1 and all(clocks[key] == 0 for key in NO_ACTIVITY),
                "component timed resident activity")
        require(run["output_sha256"] == digest(target) and run["bitwise_slices"] is True
                and run["vs_slices"] == dict(relative_l2=0.0, max_abs=0.0, differing_words=0)
                and run["vs_float64"]["differing_words"] == metrics["differing_words"]
                and all(isclose(run["vs_float64"][key], metrics[key], rel_tol=1e-12) for key in ("relative_l2", "max_abs"))
                and metrics["relative_l2"] <= .001, "component numerical comparison")
        if directory is not None:
            require((directory / f"output-{index}.f32").read_bytes() == target, "component raw output differs")
    timings = {arm: median(run["elapsed_ns"] for run in arms if run["arm"] == arm) for arm in launches}
    require(row["median_ns"] == timings, "component medians")
    return dict(pd=pd, shape=[m, k, n], mode=mode, median_ns=timings,
                relative_l2=metrics["relative_l2"], all_fp32_words_replayed=n * len(ORDER),
                stream_faster_ab=arms[1]["elapsed_ns"] < arms[0]["elapsed_ns"],
                stream_faster_ba=arms[2]["elapsed_ns"] < arms[3]["elapsed_ns"])


def model(row, directories=None):
    require(row["scope"] in ("default", "all", "reuse") and row["mode"] == "fixed" and row["prompt_rows"] == 28
            and row["weights_sha256"] == WEIGHTS and row["reference_sha256"] == REFERENCE
            and len(row["steps"]) == len(CALL_HASHES), "fixed complete-model scope")
    arm_names = ("stream", "reuse") if row["scope"] == "reuse" else ("sliced", "stream")
    totals = {arm: [0, 0] for arm in arm_names}
    require(set(row["arms"]) == set(arm_names), "model arm inventory")
    for arm in row["arms"].values():
        binding = arm["command_binding"]
        require(len(binding["commands"]) == len(CALL_HASHES) and all(map(pin, binding["commands"]))
                and all(pin(binding[key]) for key in ("images_sha256", "paired_plan_sha256", "allocations_sha256"))
                and binding["weights_sha256"] == WEIGHTS and binding["reference_sha256"] == REFERENCE,
                "captured graph command binding")
    archives = None
    if directories is not None:
        ref, sliced, stream = directories
        archives = read_reference(ref)
        names = {f"model-00-{step:02}.npz" for step in range(len(archives))}
        require(all({p.name for p in arm.glob("model-*.npz")} == names for arm in (sliced, stream)),
                "model has missing or extra logits captures")
    for step, event in enumerate(row["steps"]):
        require(event["step"] == step and event["phase"] == ("prefill" if step == 0 else "decode")
                and event["logit_words"] == VOCAB, "model capture ordering")
        for arm, physical in totals.items():
            timing = event[arm]
            require(0 < timing["submit_wait_ns"] <= timing["application_ns"]
                    and sum(timing["dispatch"]) > 0 and len(timing["dispatch"]) == 2
                    and all(type(count) is int and count >= 0 for count in timing["dispatch"]), "model timing or task count")
            physical[:] = [previous + current for previous, current in zip(physical, timing["dispatch"], strict=True)]
        bits, fp64 = event["control"], event["fp64"]
        require(fp64["archive_sha256"] == CALL_HASHES[step] and fp64["top1"] and fp64["ordered_top5"]
                and 0 <= fp64["rel_l2"] <= .001 and isfinite(fp64["max_abs"])
                and isclose(fp64["l2"] / fp64["norm_l2"], fp64["rel_l2"], rel_tol=1e-12), "model Float64 gate")
        require(bits["bitwise"] is (bits["different_fp32_words"] == 0)
                and bits["bitwise"] is (event["logits_sha256"] == bits["logits_sha256"])
                and bits["top1"] and bits["ordered_top5"], "model sliced comparison")
        if archives is not None:
            path = f"model-00-{step:02}.npz"
            replay = compare_output(capture(stream / path), capture(sliced / path), archives[step])
            require(all(event[key] == value for key, value in replay.items()), "model raw logits mismatch")
    require(totals == row["physical_tasks"], "model physical counter totals")
    timing = {arm: {key: median(event[arm][key] for event in row["steps"][1:])
                    for key in ("submit_wait_ns", "application_ns")} for arm in totals}
    require(timing == row["decode_median_ns"], "model decode medians")
    return dict(scope=row["scope"], captured_steps=len(row["steps"]), decode_median_ns=timing,
                equal_fp32_steps=sum(e["control"]["bitwise"] for e in row["steps"]),
                compared_fp32_words=len(row["steps"]) * VOCAB)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record", type=Path, default=RECORD)
    cli.add_argument("--component-readback", action="append", nargs=5, metavar=("PD", "MODE", "K", "N", "DIR"))
    cli.add_argument("--model-readback", nargs=4, action="append", metavar=("SCOPE", "REFERENCE", "CONTROL", "CANDIDATE"))
    args = cli.parse_args()
    evidence = json.loads(args.record.read_bytes())
    require(evidence["schema"] == "k2rt.stream16.v1" and evidence["component_images"] == IMAGES,
            "record or component image identity")
    for failure in evidence.get("staging_failures", ()):
        require(failure["phase"] == "host-import" and failure["physical_tasks"] == [0, 0]
                and failure["exit_code"] > 0 and failure["outputs"] == 0, "failed staging window scope")
    directory = dict((scope, (Path(ref), Path(sliced), Path(stream)))
                     for scope, ref, sliced, stream in args.model_readback or ())
    scopes = [row["scope"] for row in evidence["models"]]
    require(len(scopes) == len(set(scopes)) and set(directory) <= set(scopes), "unknown model capture scope")
    components = evidence["components"]
    keys = [(row["pd"], row["mode"], *row["shape"][1:]) for row in components]
    requested = [(tuple(map(int, fields[:4])), Path(fields[-1])) for fields in args.component_readback or ()]
    component_directories = dict(requested)
    source_keys = [(row["receipt_sha256"], *key) for row, key in zip(components, keys, strict=True)]
    require(components and len(source_keys) == len(set(source_keys)) and len(requested) == len(component_directories)
            and set(component_directories) <= set(keys), "unknown or duplicate component capture")
    for key, row in zip(keys, components, strict=True):
        print(json.dumps(component(row, component_directories.get(key)), allow_nan=False))
    for row in evidence["models"]:
        print(json.dumps(model(row, directory.get(row["scope"])), allow_nan=False))


if __name__ == "__main__":
    main()
