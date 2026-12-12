"""Admit the archived two-lane workload on distinct, verified history slots."""

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json

from compiler.v04.commands import Launch, Operation, View, overlaps

from . import archives as a, output_tiles


RECEIPT = "d258bf43a7023991456811cd7071beb8abebc48e8cc3e55e95b010307585a61b"
SIDE_CARS = (
    "36ce49594fd95274d7eb3887f170710b22e0d64222e412f3567b647f4ab7dd61",
    "f0bc41f847547e3c54d40ad1dfeb549195cd52d60aa19ddb9c43440d8d4af805",
    "6740a6edebe40705789dc4b6179385c7fa41488ab73cbaefd659e67f877e7608",
    "97ec3587974b5c1494c2f1ea718402ac772cba018043fefa04440137c8846cdd",
    "e853e385cb171a173b78513208c8d8c266e750a845fec242857663c8a9a58587",
    "f47e099adc854c4f35082c383501a09a84aabbe5c5bd8b32012974902fd674b0",
    "73a8080181f8a32dc975caabddca8952c32cbb2654e1f150f12d1c40c26af424",
    "6740a6edebe40705789dc4b6179385c7fa41488ab73cbaefd659e67f877e7608",
)
SCHEDULE = ((('A', 0),), (('A', 1),), (('B', 0),), (('B', 1), ('A', 2)),
            (('A', 3), ('B', 2)), (('B', 3), ('A', 4)), (('A', 5),), (('A', 0),))


@dataclass(frozen=True)
class BatchStep:
    step: a.Step
    histories: tuple[int, ...]
    slots: tuple[int, ...]
    lanes: tuple
    receipt: dict


def check_history(step, meta, base):
    expected = set()
    ports, names = {}, {}
    for (owner, key), view in step.io.items():
        if view.allocation != a.HISTORY:
            continue
        row = int(key.split("/")[0])
        slot, history = meta["slots"][row], meta["past"][row]
        stride = base[owner, a.HISTORY]
        within = slot * stride <= view.offset and view.offset + view.size <= (slot + 1) * stride
        a.require(within and view.size == (history + (step.tokens if history == 0 else 1)) * 1024,
                  "cache span fell outside its live slot")
        expected.add(view)
        ports.setdefault((owner, slot), []).append(view)
        names[view] = (row, key.split("/")[1])
    for views in ports.values():
        ordered = sorted(views, key=lambda v: v.offset)
        a.require(not any(overlaps(left, right) for left, right in zip(ordered, ordered[1:])),
                  "overlapping live KV tensors")
    writes = Counter()
    local = ("rope_k_append", "cache_append", "attention_scores", "causal_softmax", "attention_values")
    for index, op in enumerate(step.operations):
        if not isinstance(op, Operation):
            continue
        for view in op.arguments:
            if isinstance(view, View) and view.allocation == a.HISTORY:
                a.require(view in expected, "model command addressed undeclared or foreign history")
        if op.signature.operation in ("rope_k_append", "cache_append"):
            writes[op.arguments[-3]] += 1
        if op.signature.operation == "rope_k_append":
            region = step.operations[index:index + len(local)]
            a.require(all(isinstance(member, Operation) and member.owner == op.owner for member in region) and
                      tuple(member.signature.operation for member in region) == local, "unbound lane attention region")
            key = region[0].arguments[-3]
            value = region[1].arguments[-3]
            row, name = names[key]
            value_row, value_name = names[value]
            history = meta["past"][row]
            width = step.tokens if history == 0 else 1
            a.require((row, name.replace(".k_cache", ".v_cache")) == (value_row, value_name)
                      and region[2].arguments[1] == key and region[4].arguments[1] == value
                      and all(member.arguments[-2:] == (width, history) for member in region),
                      "lane attention accesses another request's history")
            rotary = step.io[(op.owner, "@rope")]
            expected_rotary = rotary if history == 0 else replace(rotary, offset=rotary.offset + row * 512, size=512)
            a.require(op.arguments[2] == expected_rotary, "lane attention uses a foreign absolute position")
    a.require(set(writes) == expected and set(writes.values()) == {1} and len(expected) == 84 * len(meta["slots"]),
              "incomplete KV append coverage")


def last_prefill(step):
    command = step.operations[-1]
    weight, activation, logits, n, k, tokens = command.arguments
    activation = replace(activation, offset=activation.offset + (tokens - 1) * k * 4, size=k * 4)
    logits = replace(logits, size=n * 4)
    operations = (*step.operations[:-1], replace(command, arguments=(weight, activation, logits, n, k, 1)))
    return replace(step, operations=operations, io={**step.io, (command.owner, "logits"): logits})


def prepare(root, reference, count, tile_width, compile_ops):
    directory = root / "mixed_final"
    receipt = json.loads(a.checked(directory / "receipt.json", RECEIPT))
    a.require(receipt["model"] == a.WEIGHTS and receipt["base"] == a.PLANS["graph"] and receipt["slots"] == 2
              and receipt["prompts"]["A"] == reference["prompt"], "wrong mixed archive identity")
    base, _, weights = a.load_plan(root, "graph")
    capacities = {(owner, bank): size for owner, row in enumerate(receipt["arenas"])
                  for bank, size in enumerate(row) if size}
    entries = {record["name"]: record for record in receipt["steps"]}
    batches = []
    for index, lanes in enumerate(SCHEDULE[:count]):
        name = f"live-{index}"
        meta = json.loads(a.checked(directory / (name + ".json"), SIDE_CARS[index]))
        item = entries[name]
        a.require(meta["sha256"] == item["digest"] and meta["slots"] == item["owners"] and meta["past"] == item["past"]
                  and len(set(meta["slots"])) == len(meta["slots"]) == len(lanes), "mixed step metadata disagrees with receipt")
        step = a.decode_step(directory, {**meta, "file": name + ".tsv", "symbols": {"T": meta["t"], "P": min(meta["past"])}}, capacities)
        observed = Counter(command.owner for command in step.commands if isinstance(command, Launch))
        a.require([observed[pd] for pd in (0, 1)] == item["launches"], "mixed launch distribution changed")
        check_history(step, meta, base)
        if lanes[0][1] == 0:
            step = last_prefill(step)
        if tile_width:
            operations, tiles = output_tiles.tile_step(step, tile_width)
            step = replace(step, operations=operations, output_tiles=tiles)
        step = replace(step, commands=compile_ops(step.operations, capacities))
        batches.append(BatchStep(step, tuple(meta["past"]), tuple(meta["slots"]), lanes, item))
    return capacities, tuple(batches), weights, receipt


def load_b(folder, digest, receipt):
    if folder is None:
        return None, None
    path = folder / "run.json"
    data = path.read_bytes() if digest is None else a.checked(path, digest)
    obj = json.loads(data)
    a.require(obj["weights_sha256"] == a.WEIGHTS and obj["backend"] == "direct_float64_oracle"
              and obj["prompt"] == receipt["prompts"]["B"] and obj["greedy"] == [8141, 1309, 1398, 26968],
              "independent B reference differs from pinned input and trajectory")
    a.require(len(obj["calls"]) == 4 and all(item["archive"] == f"call-{i:02d}.npz" for i, item in enumerate(obj["calls"])),
              "unexpected independent B archive")
    return obj, {"run.json": sha256(data).hexdigest(), **{item["archive"]: sha256((folder / item["archive"]).read_bytes()).hexdigest()
                                                          for item in obj["calls"]}}
