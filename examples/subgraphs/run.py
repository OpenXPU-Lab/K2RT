"""Run two model graph families and a layout control without device access."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "tensor/w8a8"))

from compiler.v01.graph import Graph, Node, Tensor, compile_graph, require
from compiler.v01.reference import execute
from review_model_rows import FROZEN, expand, read_rows
from review_upstream import bf16, f32


QWEN = {
    "q25": (3584, "model-00001-of-00002.safetensors.header.json",
            "3da203286ef5f652ced3dd56f5d4883823ab0a995ec98b53d75d196b13c35be3",
            "ec00a4fccce28d83587879e935a139f16326dfa6680eef132cd0bd4f5049a6c3"),
    "q3": (2048, "model.safetensors.header.json",
           "fb6d43ac64fac4ad556d25db07419723c234e92faa4706d421b047bde86a6f89",
           "5c924dd9c6883aca528461c4ff94fd507d8498469c78e4eb0fdbf940b9bf6820"),
}


def digest(blob):
    return sha256(blob).hexdigest()


def pack(code, values):
    return struct.pack(f"<{len(values)}{code}", *values)


def unpack(code, data):
    return struct.unpack(f"<{len(data) // struct.calcsize(code)}{code}", data)


def digits_graph(rows):
    return Graph({"x": Tensor((rows, 64), "i8"), "w1": Tensor((64, 64), "i8"), "shift": Tensor((64,), "i8"),
                  "w2": Tensor((32, 64), "i8")},
                 (Node("dot_i8", ("x", "w1"), "acc"), Node("requantize", ("acc", "shift"), "hidden"),
                  Node("dot_i8", ("hidden", "w2"), "scores")), ("scores",), ("w1", "w2", "shift"))


def digits():
    folder = HERE.parent / "digits/fixture"
    source = json.loads((folder / "training.json").read_bytes())
    rows = sorted(folder.glob("test-*"))
    require(len(rows) == 8, "frozen digits subset")
    input_rows = [(p / "x.bin").read_bytes() for p in rows]
    weights = {name: (rows[0] / file).read_bytes() for name, file in
               (("w1", "w1.bin"), ("w2", "w2.bin"), ("shift", "shifts.bin"))}
    for v, file in (("w1", "w1.bin"), ("w2", "w2.bin"), ("shift", "shifts.bin")):
        require(digest(weights[v]) == source["weights"][file] and
                all((p / file).read_bytes() == weights[v] for p in rows), "digits weight identity")
    return (digits_graph(len(rows)), {"x": b"".join(input_rows), **weights},
            {"scores": b"".join((p / "y.expected").read_bytes() for p in rows)},
            {"hidden": b"".join((p / "tmp.expected").read_bytes() for p in rows)},
            {"model": "UCI Optical Recognition of Handwritten Digits, workspace classifier",
             "oracle": "frozen trained-classifier scores and requantized feature words",
             "dataset_sha256": source["dataset_sha256"], "weights_sha256": source["weights"],
             "row_labels_and_predictions": source["device_subset_index_label_pred"]})


def qwen(model, root):
    k, header, header_hash, range_hash = QWEN[model]
    folder = root / model
    require(digest((folder / header).read_bytes()) == header_hash and
            digest((folder / "ranges.json").read_bytes()) == range_hash, "checkpoint archive metadata identity")
    locked = json.loads(FROZEN.read_bytes())["models"][model]
    with_bias = model == "q25"
    raw, ranges = read_rows(folder, model, k, locked, with_bias)
    weight = unpack("b", raw["weight"])
    scale = expand(unpack("H", raw["weight_scale"])[0])
    bias = expand(unpack("H", raw["bias"])[0]) if with_bias else None
    # Two known quantized rows scaled by an exactly representable power of two,
    # and a zero row. The independent oracle starts with their I8 values.
    qs = ([127] + [(i * 29 + token * 31) % 255 - 127 for i in range(1, k)] for token in range(2))
    tokens = [*zip(qs, (0.25, 2.0)), ([0] * k, 0.0)]
    cols = [[bf16(q * s) for q in values] for values, s in tokens]
    activations = [word for col in cols for word in (*col, 0x7fc0)]
    activations.pop()  # The final physical row does not need trailing padding.
    activations.insert(0, 0x7fc0)  # Padding is deliberately nonfinite.
    x = Tensor((k, 3), "bf16", (1, k + 1), 1)
    inputs = {"x_storage": x, "weight": Tensor((1, k), "i8"), "w_scale": Tensor((1,), "bf16")}
    payloads = {"x_storage": pack("H", activations), "weight": raw["weight"], "w_scale": raw["weight_scale"]}
    names = ("acc", "x_scale", "w_scale")
    constants = ["weight", "w_scale"]
    if with_bias:
        inputs["bias"] = Tensor((1,), "bf16")
        payloads["bias"] = raw["bias"]
        names += ("bias",)
        constants.append("bias")
    graph = Graph(inputs, (Node("transpose", ("x_storage",), "x", (1, 0)),
                           Node("row_absmax", ("x",), "peak"), Node("row_scale", ("peak",), "x_scale"),
                           Node("quantize", ("x", "peak"), "q"), Node("dot_i8", ("q", "weight"), "acc"),
                           Node("dequantize", names, "projected")), ("projected",), tuple(constants))
    accum = [sum(a * b for a, b in zip(q, weight)) for q, _ in tokens]
    weighted = [f32(f32(value) * scale) for value in accum]
    result = [bf16(f32(value * s + bias if with_bias else value * s)) for value, (_, s) in zip(weighted, tokens)]
    return graph, payloads, {"projected": pack("H", result)}, {"acc": pack("i", accum)}, {
        "model": locked["repo"], "revision": locked["revision"],
        "scope": "layer 0 q_proj, output channel 0, full reduction K, two synthetic activations and one zero row",
        "oracle": "exact I32 from the independently constructed I8 tokens; one FP32 round for power-of-two scale plus bias",
        "checkpoint_range_sha256": {name: item["sha256"] for name, item in ranges.items()},
        "checkpoint_header_sha256": header_hash, "range_archive_sha256": range_hash,
        "bf16_output_words": [hex(v) for v in result], "i32_accumulators": accum}


def layout():
    graph = Graph({"a": Tensor((3, 2, 4), "f32", (24, 8, 1), 2), "b": Tensor((1, 4), "f32", (0, 2), 1)},
                  (Node("add", ("a", "b"), "sum"), Node("relu", ("sum",), "y")), ("y",))
    a = [float("nan")] * (graph.inputs["a"].span_bytes // 4)
    result = []
    for batch in range(3):
        for row in range(2):
            for col in range(4):
                v = float(5 * batch + 2 * row - 3 * col - 4)
                a[2 + batch * 24 + row * 8 + col] = v
                result.append(max(0, v + col * 2))
    b = [float("nan"), 0.0, float("nan"), 2.0, float("nan"), 4.0, float("nan"), 6.0]
    return graph, {"a": pack("f", a), "b": pack("f", b)}, {"y": pack("f", result)}, {}, {
        "model": None, "oracle": "independent evaluation of the closed-form indexed FP32 fixture"}


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def run(name, fixture, root, use_iree):
    graph, payloads, expected, diagnostics, provenance = fixture
    out = root / name
    out.mkdir()
    plan = compile_graph(graph)
    native, receipt = execute(plan, payloads)
    require(native == expected, f"native oracle discrepancy in {name}")
    unfused = Graph(graph.inputs, graph.nodes, (*graph.outputs, *diagnostics), graph.constants)
    values, unfused_receipt = execute(compile_graph(unfused, fuse=False), payloads)
    require(values == expected | diagnostics, f"unfused or intermediate oracle discrepancy in {name}")
    write_json(out / "plan.json", plan.report())
    write_json(out / "provenance.json", provenance)
    write_json(out / "native.json", receipt)
    write_json(out / "native-unfused.json", unfused_receipt)
    artifacts = {f"input-{v}": b for v, b in payloads.items()} | {f"native-{v}": b for v, b in native.items()}
    artifacts |= {f"oracle-{v}": b for v, b in (expected | diagnostics).items()}
    iree_receipt = None
    if use_iree:
        from compiler.v01.iree import execute as execute_iree

        values, iree_receipt = execute_iree(plan, payloads, out)
        require(values == expected, f"IREE oracle discrepancy in {name}")
        write_json(out / "iree.json", iree_receipt)
        artifacts |= {f"iree-{v}": b for v, b in values.items()}
    for v, blob in artifacts.items():
        (out / f"{v}.bin").write_bytes(blob)
    return {"status": "pass", "logical_operations": [node.op for node in graph.nodes],
            "logical_signed_i8_macs": plan.logical_macs, "planned_native_commands": len(plan.commands),
            "native": receipt, "iree": iree_receipt,
            "artifacts_sha256": {v + ".bin": digest(blob) for v, blob in artifacts.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-rows", type=Path, help="directory of pinned Qwen rows supplied by the user")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--iree", action="store_true")
    parser.add_argument("--cpu-owner-lib", type=Path)
    args = parser.parse_args()
    require(args.cpu_owner_lib is None or args.iree, "fixed CPU owner replay requires the reviewed Stream handoff")
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any(args.out.iterdir()), "require a new empty output directory")
    result = {}
    fixtures = [("digits", digits())]
    if args.model_rows is not None:
        fixtures.extend((name, qwen(name, args.model_rows)) for name in ("q25", "q3"))
    fixtures.append(("layout", layout()))
    for name, case in fixtures:
        result[name] = run(name, case, args.out, args.iree)
        print(name, "PASS", result[name]["logical_signed_i8_macs"], "logical signed I8 MACs", flush=True)
    fixed = None
    if args.iree:
        from compiler.v01.fixed import run_cpu_owner, static_handoff

        fixed_out = args.out / "fixed-digits"
        fixed_out.mkdir()
        fixed = static_handoff(compile_graph(digits_graph(1)), fixed_out)
        write_json(fixed_out / "handoff.json", fixed)
        if args.cpu_owner_lib:
            _, digit_payloads, expected, diagnostics, _ = fixtures[0][1]
            fixed["owner_mock"] = run_cpu_owner(fixed_out, args.cpu_owner_lib.resolve(), digit_payloads,
                                                expected["scores"], diagnostics["hidden"])
            write_json(fixed_out / "owner.json", fixed["owner_mock"])
    write_json(args.out / "summary.json", {"schema": "k2rt.graph.examples.v01", "mode": "cpu-only",
                                            "comparison": "bitwise oracle for each requested entry",
                                            "fixed_digit_shape_handoff": fixed, "cases": result})


if __name__ == "__main__":
    main()
