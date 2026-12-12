"""Derived MiniCPM fixture profiles, validated against immutable archives."""

from dataclasses import replace

from compiler.v04.commands import Launch, Operation, View

from . import archives as a


def single_last(root):
    caps, source, weights = a.load_plan(root, "single")
    _, reference, reference_weights = a.load_plan(root, "last")
    source_spans = {w.view: w.file_offset for w in weights}
    ref_spans = {w.view: w.file_offset for w in reference_weights}
    steps = []
    for step, known in zip(source, reference, strict=True):
        op, known_op = step.operations[-1], known.operations[-1]
        a.require(isinstance(op, Operation) and isinstance(known_op, Operation) and
                  op.signature.operation == known_op.signature.operation == "project", "unexpected final projection")
        weight, x, logits, n, k, t = op.arguments
        known_weight, known_x, known_logits, known_n, known_k, known_t = known_op.arguments
        a.require((step.tokens, step.past, n, k, t) == (known.tokens, known.past, known_n, known_k, known.tokens)
                  and known_t == 1 and x.size == t * known_x.size and logits.size == t * known_logits.size
                  and source_spans[weight] == ref_spans[known_weight] and
                  step.io[(op.owner, "logits")] == logits and known.io[(known_op.owner, "logits")] == known_logits,
                  "single and last archives disagree on the output-head contract")
        source_rms, reference_rms = step.operations[-2], known.operations[-2]
        a.require(source_rms.arguments[2] == x and known_x.offset == reference_rms.arguments[2].offset + (t - 1) * known_x.size,
                  "last projection does not consume the final normalized row")
        x = replace(x, offset=x.offset + (t - 1) * known_x.size, size=known_x.size)
        logits = replace(logits, size=known_logits.size)
        operations = (*step.operations[:-1], replace(op, arguments=(weight, x, logits, n, k, 1)))
        commands = a.compile_operations(operations, caps)
        actual = next(cmd for cmd in reversed(commands) if isinstance(cmd, Launch))
        expected = next(cmd for cmd in reversed(known.commands) if isinstance(cmd, Launch))
        a.require(actual.kernel.symbol == expected.kernel.symbol and actual.arguments[-3:] == expected.arguments[-3:],
                  "derived final projection differs from pinned last-row image and scalars")
        io = {**step.io, (op.owner, "logits"): logits}
        steps.append(replace(step, operations=operations, commands=commands, io=io))
    io_cap = max(v.offset + v.size for step in steps for v in step.io.values() if v.allocation == a.IO)
    caps = {**caps, (0, a.IO): io_cap}
    steps = tuple(replace(step, commands=a.compile_operations(step.operations, caps)) for step in steps)
    return caps, steps, weights


def move_single_owner(capacities, steps, weights, target, compile_ops):
    a.require({owner for owner, _ in capacities} == {0}, "whole-model relocation requires a single-owner source")

    def relocate(view):
        return replace(view, owner=target)

    locations = {(target, slot): size for (_, slot), size in capacities.items()}
    moved = []
    for step in steps:
        a.require(all(isinstance(op, Operation) and op.owner == 0 for op in step.operations),
                  "whole-model relocation does not accept ownership handoffs")
        ops = tuple(replace(op, owner=target,
                            arguments=tuple(relocate(arg) if isinstance(arg, View) else arg for arg in op.arguments))
                    for op in step.operations)
        io = {(target, name): relocate(view) for (_, name), view in step.io.items()}
        moved.append(replace(step, operations=ops, commands=compile_ops(ops, locations), io=io))
    return locations, tuple(moved), tuple(replace(weight, view=relocate(weight.view)) for weight in weights)
