"""Adapt a typed SSA command chain to the existing CPU mock scheduler."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from types import MappingProxyType

from runtime.scheduler.chain import ChainQueue, Stage
from runtime.scheduler.host_stream import ChainRequest
from runtime.scheduler.mock_chain import BACKEND, MockLane

from .graph import Command, Plan, Tensor, require
from .reference import View, bind_tensor, evaluate


@dataclass(frozen=True)
class Operand:
    tensor: Tensor
    constant_offset: int | None


@dataclass(frozen=True)
class Program:
    stage: Stage
    command: Command
    args: tuple[Operand, ...]
    result: Tensor


@dataclass(frozen=True)
class CompiledChain:
    input_name: str
    input_tensor: Tensor
    programs: tuple[Program, ...]
    packed_constants: tuple[tuple[str, bytes], ...]

    @property
    def stages(self):
        return tuple(p.stage for p in self.programs)

    def request(self, activation, *, pins=None):
        bind_tensor(self.input_name, self.input_tensor, activation)
        return ChainRequest.capture(self.stages, activation, dict(self.packed_constants), pins=pins)

    def queue(self, budgets, *, host_link=None, host_io=None, lanes=None):
        budgets = tuple(budgets)
        programs = MappingProxyType({p.stage.name: p for p in self.programs})

        def create(pd):
            lane = ReferenceLane(pd, budgets[pd].capacity - budgets[pd].reserved, programs)
            if lanes is not None:
                lanes[pd] = lane
            return lane

        return ChainQueue(budgets, create, backend=BACKEND, host_link=host_link, host_io=host_io)


def adapt_chain(plan, constants):
    """Bind stage-local read-only operand spans without decoding I8 or BF16."""
    require(isinstance(plan, Plan), "compile_graph Plan required")
    require(not plan.aliases, "scheduler chain cannot bind SSA aliases")
    require(plan.commands and len(plan.graph.outputs) == 1, "scheduler chain requires one terminal output")
    constants = dict(constants)
    require(set(constants) == set(plan.graph.constants), "compiled constant bindings differ from graph")
    dynamic = tuple(v for v in plan.graph.inputs if v not in constants)
    require(len(dynamic) == 1, "scheduler chain requires one dynamic input")
    for v, blob in constants.items():
        bind_tensor(v, plan.tensors[v], blob)

    prior, = dynamic
    programs, bindings = [], []
    for index, command in enumerate(plan.commands):
        require({v for v in command.inputs if v not in constants} == {prior},
                "stage requires exactly the previous activation as its sole live-in")
        packed, offsets, arguments = bytearray(), {}, []
        for v in command.inputs:
            if v in constants and v not in offsets:
                offsets[v] = len(packed)
                packed.extend(constants[v])
            arguments.append(Operand(plan.tensors[v], offsets.get(v)))
        result = plan.tensors[command.output]
        require(result.layout == "dense" and result.span_bytes == result.bytes, "dense stage output required")
        descriptor = json.dumps({"index": index, "command": asdict(command), "result": asdict(result),
                                 "arguments": [asdict(a) for a in arguments]}, sort_keys=True, separators=(",", ":"))
        tag = sha256(descriptor.encode("ascii")).hexdigest()
        stage = Stage(f"{index}:{command.op}:{tag}", result.span_bytes, weight_bytes=len(packed))
        programs.append(Program(stage, command, tuple(arguments), result))
        if packed:
            bindings.append((stage.name, bytes(packed)))
        prior = command.output
    require(plan.graph.outputs == (prior,), "scheduler chain output must be its terminal activation")
    return CompiledChain(dynamic[0], plan.tensors[dynamic[0]], tuple(programs), tuple(bindings))


class ReferenceLane(MockLane):
    """The same bounded mock address space, with compiled CPU numeric operations."""
    def __init__(self, pd, capacity, programs):
        super().__init__(pd, capacity)
        self.programs = programs
        self.stages_executed = []

    def execute(self, stage, inp, weight, state, scratch, out):
        program = self.programs.get(stage.name)
        require(program is not None and stage == program.stage and state is None and scratch is None,
                "compiled mock stage identity or workspace mismatch")
        source = memoryview(self._bytes(inp)).toreadonly()
        packed = memoryview(self._bytes(weight)).toreadonly() if weight is not None else memoryview(b"")
        target = self._bytes(out)
        require(len(packed) == stage.weight_bytes and len(target) == stage.output_bytes, "compiled mock stage span")
        args = []
        for operand in program.args:
            offset = operand.constant_offset
            span = operand.tensor.span_bytes
            backing = source if offset is None else packed[offset:offset+span]
            require(len(backing) == span, "operand outside scheduled allocation")
            args.append(View(operand.tensor, backing))
        self.counters["launches"] += 1
        self.events.append(("execute", stage.name))
        evaluate(program.command, args, View(program.result, target))
        self.stages_executed.append({"stage": stage.name, "operation": program.command.op,
                                     "input_bytes": len(source), "output_bytes": len(target),
                                     "input_sha256": sha256(source).hexdigest(), "output_sha256": sha256(target).hexdigest()})
