"""Execute the typed plan in CPU-owned storage."""
from dataclasses import dataclass
from time import perf_counter_ns

from compiler.v01.graph import require

from .compiler import Plan, run_command
from .ir import dynamic_bytes


@dataclass(frozen=True)
class Execution:
    outputs: dict
    metrics: dict


def bind_inputs(plan, bindings, *, retained=()):
    require(isinstance(plan, Plan) and bindings.keys() == plan.graph.inputs.keys(), "input names differ from compiled graph")
    bound = {name: plan.tensors[name].check(value, name) for name, value in bindings.items()}
    return {name: dynamic_bytes(value, plan.tensors[name]) for name, value in bound.items()
            if name in plan.lifetimes and name not in retained}


def argument(plan, name, buffer):
    result = plan.tensors[name].view(buffer)
    result.setflags(write=False)
    return result


def execute_cpu(plan, bindings):
    begin = perf_counter_ns()
    external = bind_inputs(plan, bindings)
    require(all("cpu" in c.routes for c in plan.commands), "compiled graph has a command without CPU execution")
    slots = tuple(bytearray(n) for n in plan.slot_bytes)

    def backing(root):
        if root in external:
            return external[root]
        if root in plan.graph.constants:
            return plan.graph.constants[root].buffer
        index = plan.slots.get(root)
        return bytearray() if index is None else slots[index]

    def read(name):
        return argument(plan, name, backing(plan.root(name)))

    for command in plan.commands:
        args = tuple(read(name) for name in command.inputs)
        results = tuple(plan.tensors[name].view(backing(name)) for name in command.outputs)
        run_command(plan, command, args, results)
    outputs = {name: read(name).copy(order="C") for name in plan.outputs}
    end = perf_counter_ns()
    return Execution(outputs, {"backend": "k2rt.cpu.numpy/v02", "plan_identity": plan.identity,
                               "dispatches": len(plan.commands), "elapsed_ns": end - begin,
                               "planned_cpu_tensor_scratch_bytes": sum(plan.slot_bytes),
                               "input_span_bytes": sum(map(len, external.values())),
                               "output_bytes": sum(v.nbytes for v in outputs.values())})
