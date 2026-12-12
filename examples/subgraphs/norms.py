"""Validate dependency chains containing softmax and RMSNorm with archived actual model data."""
from argparse import ArgumentParser
from math import exp, fsum, isfinite, sqrt
from pathlib import Path
import json
import os

from run import Graph, Node, Tensor, compile_graph, digest, execute, pack, require, unpack, write_json
from examples.minicpm.verify_adjacent import reference as archived_minicpm_reference


ATTENTION = {
    "http-1-score.bin": "49bbb5627677cd080a93d10440a078d651839cf2384e334416af28ff0146f1fd",
    "http-1-mask.bin": "cf15578153b9d2aa0bb3e34caff0380d95b3a31fd6f96b8e0194e88e0206a66f",
    "http-1-p.bin": "b6eb6186d4c5593feeb4710351c4e63228790e6481c218542ab44778406601bd",
    "http-1-softmax-params.bin": "42cefbe8ad54a5e1e4de461a5759ff8a8a1316f2a5ede799bdd5c93c24c6e754",
}
MINICPM = {
    "projection.f16": "3b75e31ef89c64b8f34dfa9cc74e9c39a38a30a0eca867008a3b7a92109cb873",
    "residual-input.f16": "1edbf5f1e3090e382c96bd3013e183bc3725e63a75bdac1e0dcbca82e6fc4cc5",
    "gamma.f16": "b5994b227bb8885af109db37788ccd03437c94ff3a9b06e3f8139362eae821cd",
    "norm.f16": "478abd8d778463e417bc2a15b0276842b65abcc444a129b9cad5feb1861d9077",
    "reference-residual.f16": "fbaa7f4293a32c68c0a214b01bce8e17abd84d32546efc19873ccb367deac71f",
    "config.json": "59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180",
}


def read_pinned(folder, pins):
    root = Path(os.environ["K2RT_SUBGRAPH_FIXTURES"])
    contents = {v: (root / folder / v).read_bytes() for v in pins}
    require({v: digest(b) for v, b in contents.items()} == pins, "archived fixture SHA-256 mismatch")
    return contents


def padded(code, values, dummy):
    return pack(code, [item for value in values for item in (dummy, value)])


def softmax_oracle(values, mask):
    live = [v for v, flag in zip(values, mask) if flag]
    if not live:
        return [0.0] * len(values)
    maximum = max(live)
    numerators = [exp(v - maximum) if flag else 0.0 for v, flag in zip(values, mask)]
    denominator = fsum(numerators)
    return [v / denominator for v in numerators]


def attention():
    a = read_pinned("attention", ATTENTION)
    scores = unpack("f", a["http-1-score.bin"])
    mask = unpack("f", a["http-1-mask.bin"])
    factor, *unused = unpack("f", a["http-1-softmax-params.bin"])
    require(set(mask) == {0.0, float("-inf")} and not any(unused), "archived mask or scale contract")
    keep = [int(m == 0) for m in mask]
    heads, width = 16, 256
    require(len(scores) == heads * width and sum(keep) == 29, "archived attention geometry")
    expected = []
    for idx in range(0, len(scores), width):
        expected += softmax_oracle([factor * s for s in scores[idx:idx+width]], keep)
    graph = Graph({"score_storage": Tensor((1, heads, width, 1), "f32", (8192, 512, 2, 1), 1),
                   "scale": Tensor((1,), "f32"), "keep": Tensor((width,), "i8", (2,), 1)},
                  (Node("transpose", ("score_storage",), "score", (0, 1, 3, 2)),
                   Node("mul", ("score", "scale"), "logits"), Node("softmax", ("logits", "keep"), "p")), ("p",))
    return graph, {"score_storage": padded("f", scores, float("nan")), "scale": pack("f", [factor]),
                   "keep": padded("b", keep, -11)}, "p", expected, unpack("f", a["http-1-p.bin"]), 2e-6, {
        "scope": "archived MiniCPM5-2B-Q8_0 layer-0 decode QK score, position 28, 16 × 256, 29 valid keys per head",
        "oracle": "independent binary64 max-subtracted exp and math.fsum",
        "historical_comparison": "archived FP32 probability words from the same stage, model inputs unchanged",
        "source_sha256": ATTENTION, "row_width": width, "mask": keep}


def rms():
    a = read_pinned("rms", MINICPM)
    config = json.loads(a["config.json"])
    width = config["hidden_size"]
    epsilon_bytes = pack("f", [config["rms_norm_eps"]])
    epsilon, = unpack("f", epsilon_bytes)
    require(config["_name_or_path"] == "openbmb/MiniCPM5-2B" and width == 2048, "MiniCPM identity")
    projection, residual, weights = [unpack("e", a[v + ".f16"]) for v in ("projection", "residual-input", "gamma")]
    captured_residue, captured_norm = archived_minicpm_reference(a["projection.f16"], a["residual-input.f16"],
                                                                 a["gamma.f16"], epsilon, 1)
    require(captured_residue == a["reference-residual.f16"] and captured_norm == a["norm.f16"],
            "historic FP16 contract failed independent byte replay")
    summed = [u + v for u, v in zip(projection, residual)]
    inv = 1 / sqrt(fsum(v*v for v in summed) / width + epsilon)
    expected = [v * inv * w for v, w in zip(summed, weights)]
    shape = (1, 1, width)
    graph = Graph({"projection": Tensor(shape, "f32", (width*4, width*3, 2), 1), "residual": Tensor(shape, "f32"),
                   "gamma": Tensor((width,), "f32"), "epsilon": Tensor((1,), "f32")},
                  (Node("add", ("projection", "residual"), "residual_sum"),
                   Node("rms_norm", ("residual_sum", "gamma", "epsilon"), "norm")), ("norm",), ("gamma", "epsilon"))
    return graph, {"projection": padded("f", projection, float("nan")), "residual": pack("f", residual),
                   "gamma": pack("f", weights), "epsilon": epsilon_bytes}, "norm", expected, unpack("e", captured_norm), 7e-4, {
        "source_sha256": MINICPM, "model": config["_name_or_path"], "scope": "actual L0 O projection plus residual -> post-attention RMSNorm",
        "oracle": "independent binary64 using math.fsum and exact FP16 input expansion",
        "historical_comparison": "fixed MiniCPM FP16 norm with intermediate residual rounding; historical replayer bitwise checked",
        "historic_exact_residual_words": width, "historic_exact_norm_words": width}


def stress():
    x = [12500., 12499., -12500., -12500., -12499., -12498.]
    mask = [1, 1, 1, 0, 0, 0]
    expected = softmax_oracle(x[:3], mask[:3]) + [0.0] * 3
    shape = (2, 3)
    graph = Graph({"x": Tensor(shape, "f32"), "mask": Tensor(shape, "i8")},
                  (Node("softmax", ("x", "mask"), "p"),), ("p",))
    return graph, {"x": pack("f", x), "mask": pack("b", mask)}, "p", expected, None, None, {
        "scope": "rank-2 FP32 stress with large scores and an all-masked row", "row_width": 3, "mask": mask}


def unmasked():
    shape = (1, 2, 5)
    rows = [[55., 57., 60., 45., 9.], [-100., -100., -100., -100., -100.]]
    graph = Graph({"x": Tensor(shape, "f32")}, (Node("softmax", ("x",), "p"),), ("p",))
    return graph, {"x": pack("f", [v for row in rows for v in row])}, "p", [
        v for row in rows for v in softmax_oracle(row, [1]*len(row))], None, None, {"scope": "rank-3 unmasked softmax"}


def compare(actual, expected, label, historical=None, historic_limit=None):
    got = unpack("f", actual)
    require(len(got) == len(expected) and all(isfinite(v) for v in got), f"nonfinite or wrong result size in {label}")
    errors = [abs(a - b) for a, b in zip(got, expected)]
    i = max(range(len(got)), key=lambda j: errors[j] / (3e-6 + 3e-6 * abs(expected[j])))
    require(errors[i] <= 3e-6 + 3e-6 * abs(expected[i]),
            f"independent oracle mismatch in {label}, element {i}, actual {got[i]}, oracle {expected[i]}")
    response = {"oracle_max_abs": max(errors), "threshold": "3e-6 + 3e-6 × abs(oracle)"}
    if historical is not None:
        error = max(abs(a - b) for a, b in zip(got, historical))
        require(len(historical) == len(got) and error <= historic_limit, f"historic oracle mismatch in {label}")
        response.update(historical_max_abs=error, historical_threshold_abs=historic_limit)
    return response


def verify_mask(blob, meta):
    if "mask" not in meta:
        return
    got = unpack("f", blob)
    mask, width = meta["mask"], meta["row_width"]
    for start in range(0, len(got), width):
        row = got[start:start + width]
        keep = mask[start:start + width] if len(mask) == len(got) else mask
        require(abs(fsum(row) - int(any(keep))) <= 2e-6 and all(v >= 0 for v in row), "softmax row sum")
        require(all(flag or blob[4 * (start + j):4 * (start + j + 1)] == bytes(4) for j, flag in enumerate(keep)),
                "softmax masked lane must be exact +0")


def run_fixture(out, fixture, use_iree):
    graph, data, name, expected, historic, threshold, meta = fixture
    out.mkdir()
    plan = compile_graph(graph)
    native, report = execute(plan, data)
    reports = {"native": report}
    (out / "native.bin").write_bytes(native[name])
    (out / "oracle-f32.bin").write_bytes(pack("f", expected))
    for v, blob in data.items():
        (out / ("input-" + v + ".bin")).write_bytes(blob)
    write_json(out / "plan.json", plan.report())
    write_json(out / "provenance.json", meta)
    errors = {"native": compare(native[name], expected, "native", historic, threshold)}
    verify_mask(native[name], meta)
    artifacts = {"native": native[name], "oracle-f32": pack("f", expected)}
    if use_iree:
        from compiler.v01.iree import execute as execute_iree

        iree, reports["iree"] = execute_iree(plan, data, out)
        (out / "iree.bin").write_bytes(iree[name])
        verify_mask(iree[name], meta)
        errors["iree"] = compare(iree[name], expected, "IREE", historic, threshold)
        artifacts["iree"] = iree[name]
    return {"status": "pass", "observations": reports, "comparison": errors, "values_checked": len(expected),
            "output_sha256": {v: digest(b) for v, b in artifacts.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iree", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any(args.out.iterdir()), "require a new empty output directory")
    results = {}
    cases = (attention, rms, stress, unmasked) if os.environ.get("K2RT_SUBGRAPH_FIXTURES") else (stress, unmasked)
    for case in cases:
        name = case.__name__
        results[name] = run_fixture(args.out / name, case(), args.iree)
        print(name, "PASS", results[name]["values_checked"], "values", results[name]["comparison"], flush=True)
    write_json(args.out / "summary.json", {"mode": "cpu-only", "cases": results})


if __name__ == "__main__":
    main()
