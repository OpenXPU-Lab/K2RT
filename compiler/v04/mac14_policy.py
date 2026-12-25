# SPDX-License-Identifier: Apache-2.0
"""Choose measured three-row INT8 providers before encoding a replay graph."""

from dataclasses import replace
from statistics import median

from . import mac14, mac14_pipe
from .commands import Launch, check_launch

NATIVE = {"mac": mac14.PRODUCT, "pipe": mac14_pipe.PRODUCT,
          "batch": mac14_pipe.BATCH, "dual": mac14_pipe.DUAL}
FORMAT = "kl1.i8.row3.unit.fp32.v1"


def decide(records, pins, *, margin=0.02):
    """Require strict two-order wins over warm baseline, separately per PD.

    The calibration producer must verify the device and SDK identities, admit
    the binaries, and check each output against an independent integer oracle.
    These records can only narrow a choice between already admitted binaries.
    """
    if not 0 <= margin < 1:
        raise ValueError("invalid timing margin")
    result = {}
    for record in records:
        key = record["pd"], record["n"], record["k"]
        pd, n, k = key
        if (not all(type(v) is int for v in key) or pd not in (0, 1) or key in result
                or k > mac14_pipe.MAX_K or record["contract"] != FORMAT
                or record["bitwise"] is not True):
            raise ValueError("invalid calibration geometry, precision or identity")
        mac14.product_spans((n, k))
        measured = record["measurements"]
        if "xdnn" not in measured or not set(measured) <= set(pins):
            raise ValueError("missing baseline or unbound implementation")
        scores = {}
        for variant, arm in measured.items():
            if arm["sha256"] != pins[variant]:
                raise ValueError("implementation identity mismatch")
            if variant != "xdnn":
                NATIVE[variant].pointer_spans((n, k))
            samples = arm["paired_ns"]
            if (len(samples) < 3 or any(len(pair) != 2 or any(type(t) is not int or t <= 0 for t in pair)
                                        for pair in samples)):
                raise ValueError("need repeated forward and reverse hot measurements")
            scores[variant] = tuple(median(order) for order in zip(*samples))
        if len({len(a["paired_ns"]) for a in measured.values()}) != 1:
            raise ValueError("unbalanced timing samples")
        winners = [v for v, score in scores.items() if v != "xdnn" and
                   all(x < y * (1 - margin) for x, y in zip(score, scores["xdnn"]))]
        result[key] = min(winners, key=lambda v: (sum(scores[v]), v), default="xdnn")
    return result


def transform(steps, capacities, choices):
    """Leave unknown shapes and unproven wins on the original product."""
    def eligible(pd, n, k):
        return choices.get((pd, n, k), "xdnn") in NATIVE

    steps, caps = mac14.transform(steps, capacities, eligible=eligible, require_change=False)
    out = []
    for step in steps:
        commands = []
        for cmd in step.commands:
            if isinstance(cmd, Launch) and cmd.kernel == mac14.PRODUCT:
                n, k = cmd.arguments[-2:]
                cmd = replace(cmd, kernel=NATIVE[choices[cmd.owner, n, k]])
                check_launch(cmd, cmd.kernel, caps)
            commands.append(cmd)
        out.append(replace(step, commands=tuple(commands)))
    return tuple(out), caps
