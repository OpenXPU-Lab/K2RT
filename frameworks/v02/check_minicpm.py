"""Run a real archived MiniCPM5-2B residual/RMS boundary on CPU frameworks."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


PIN = {
    "projection": "3b75e31ef89c64b8f34dfa9cc74e9c39a38a30a0eca867008a3b7a92109cb873",
    "residual-input": "1edbf5f1e3090e382c96bd3013e183bc3725e63a75bdac1e0dcbca82e6fc4cc5",
    "gamma": "b5994b227bb8885af109db37788ccd03437c94ff3a9b06e3f8139362eae821cd",
    "norm": "478abd8d778463e417bc2a15b0276842b65abcc444a129b9cad5feb1861d9077",
    "reference-residual": "fbaa7f4293a32c68c0a214b01bce8e17abd84d32546efc19873ccb367deac71f",
    "config": "59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180",
}
WIDTH = 2048


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fixture(root):
    raw = {key: (root / ("config.json" if key == "config" else f"{key}.f16")).read_bytes() for key in PIN}
    ensure({key: sha(value) for key, value in raw.items()} == PIN, "archived fixture identity differs")
    config = json.loads(raw.pop("config"))
    ensure(config["_name_or_path"] == "openbmb/MiniCPM5-2B" and config["hidden_size"] == WIDTH,
           "unexpected model fixture")
    return config, raw


def compare(np, actual, expected, artifact, allowed_ulp):
    wanted = np.frombuffer(expected, dtype="<f2").reshape(1, WIDTH)
    ensure(actual.shape == wanted.shape and actual.dtype == wanted.dtype and np.isfinite(actual).all(),
           "CPU framework output shape or dtype")
    artifact.write_bytes(actual.tobytes())
    actual_bits, wanted_bits = actual.view("<u2"), wanted.view("<u2")
    exact = int(np.count_nonzero(actual_bits == wanted_bits))
    indices = np.flatnonzero(actual_bits != wanted_bits)
    def ordered(bits):
        bits = bits.astype(np.int32)
        return np.where(bits & 0x8000, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)
    max_ulp = int(np.max(np.abs(ordered(actual_bits) - ordered(wanted_bits))))
    difference = float(np.max(np.abs(actual.astype(np.float32) - wanted.astype(np.float32))))
    ensure(max_ulp <= allowed_ulp and (allowed_ulp or exact == WIDTH), "archived FP16 output exceeds numerical contract")
    return {"equal_words": exact, "total_words": WIDTH, "max_abs": difference, "max_ulp": max_ulp,
            "allowed_ulp": allowed_ulp, "different_indices": indices.tolist(), "sha256": sha(actual.tobytes())}


def check_torch(torch, values, epsilon):
    ensure(torch.__version__ == "2.11.0+cpu" and torch.version.cuda is None, "unexpected PyTorch build")
    torch.set_num_threads(1)

    def boundary(proj, old, gamma):
        if any(t.shape != (1, WIDTH) or t.dtype != torch.float16 or t.device.type != "cpu"
               for t in (proj, old, gamma)):
            raise ValueError("expected explicit CPU FP16 [1,2048] tensors")
        full = proj.float().add(old.float())
        scale = full.square().mean(dim=-1, keepdim=True).add(epsilon).rsqrt()
        residual = full.half()
        return residual.float().mul(scale).mul(gamma.float()).half(), residual

    x, old, gamma = (torch.from_numpy(values[name].copy()) for name in ("projection", "residual-input", "gamma"))
    with torch.inference_mode():
        norm, residual = boundary(x, old, gamma)
        for wrong in (old[:, :-1], old.float()):
            try:
                boundary(x, wrong, gamma)
            except ValueError as error:
                ensure("CPU FP16" in str(error), "unexpected PyTorch rejection")
            else:
                raise ValueError("malformed PyTorch input accepted")
    libs = Path(torch.__file__).parent / "lib"
    return norm.numpy(), residual.numpy(), {
        "version": torch.__version__, "execution": "CPU ATen eager arithmetic",
        "wrong_shape_and_dtype_rejections": 2, "extension_sha256": file_sha(torch._C.__file__),
        "libtorch_cpu_sha256": file_sha(libs / "libtorch_cpu.so"),
        "source_version": torch.version.git_version,
    }


def check_ort(np, onnx, ort, values, epsilon, out):
    ensure(ort.__version__ == "1.23.2" and onnx.__version__ == "1.19.1", "unexpected ORT/ONNX build")
    h = onnx.helper
    half, f32 = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT
    x, old, gamma = ["projection", "residual-input", "gamma"]
    nodes = [
        h.make_node("Cast", [x], ["a"], to=f32),
        h.make_node("Cast", [old], ["b"], to=f32),
        h.make_node("Cast", [gamma], ["g"], to=f32),
        h.make_node("Add", ["a", "b"], ["sum"]),
        h.make_node("Mul", ["sum", "sum"], ["squared"]),
        h.make_node("ReduceMean", ["squared", "axes"], ["ms"], keepdims=1),
        h.make_node("Add", ["ms", "epsilon"], ["var"]),
        h.make_node("Sqrt", ["var"], ["sqrt"]),
        h.make_node("Reciprocal", ["sqrt"], ["scale"]),
        h.make_node("Cast", ["sum"], ["residual"], to=half),
        h.make_node("Cast", ["residual"], ["rounded"], to=f32),
        h.make_node("Mul", ["rounded", "scale"], ["scaled"]),
        h.make_node("Mul", ["scaled", "g"], ["weighted"]),
        h.make_node("Cast", ["weighted"], ["norm"], to=half),
    ]
    inputs = [h.make_tensor_value_info(name, half, [1, WIDTH]) for name in (x, old, gamma)]
    outputs = [h.make_tensor_value_info(name, half, [1, WIDTH]) for name in ("norm", "residual")]
    constants = [h.make_tensor("axes", onnx.TensorProto.INT64, [1], [1]),
                 h.make_tensor("epsilon", f32, [], [epsilon])]
    model = h.make_model(h.make_graph(nodes, "MiniCPM5ArchivedResidualRMS", inputs, outputs, constants),
                         opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    blob = model.SerializeToString()
    (out / "minicpm-boundary.onnx").write_bytes(blob)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_profiling = True
    options.profile_file_prefix = str(out / "ort-operators")
    session = ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    ensure(session.get_providers() == ["CPUExecutionProvider"], "implicit ORT provider")
    norm, residual = session.run(None, values)
    for changed in (values[old][:, :-1], values[old].astype(np.float32)):
        try:
            session.run(None, {**values, old: changed})
        except ort.capi.onnxruntime_pybind11_state.InvalidArgument:
            pass
        else:
            raise ValueError("malformed ORT input accepted")
    trace = Path(session.end_profiling())
    events = [event["args"] for event in json.loads(trace.read_bytes())
              if event.get("cat") == "Node" and "provider" in event.get("args", {})]
    ensure(len(events) == len(nodes) and all(event["provider"] == "CPUExecutionProvider" for event in events),
           "unexpected ORT execution provider or graph coverage")
    return norm, residual, {
        "version": ort.__version__, "onnx_version": onnx.__version__, "execution": "explicit CPUExecutionProvider",
        "python_fallback": False, "wrong_shape_and_dtype_rejections": 2,
        "profile_file": trace.name, "profile_sha256": file_sha(trace), "executed_nodes": len(events),
        "graph_nodes": len(nodes), "onnx_sha256": sha(blob),
        "extension_sha256": file_sha(ort.capi.onnxruntime_pybind11_state.__file__),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    config, raw = fixture(args.fixture)
    epsilon = struct.unpack("<f", struct.pack("<f", config["rms_norm_eps"]))[0]
    values = {name: np.frombuffer(raw[name], dtype="<f2").reshape(1, WIDTH)
              for name in ("projection", "residual-input", "gamma")}
    result = {"model": config["_name_or_path"], "architecture": config["architectures"][0],
              "layers_total": config["num_hidden_layers"], "boundaries_per_framework": 1,
              "scope": "archived layer 0 O projection -> residual and post-attention RMS",
              "fixture_sha256": PIN, "epsilon_f32": epsilon, "device_execution": False,
              "frameworks": {}}
    for name, run in (("pytorch", lambda: check_torch(torch, values, epsilon)),
                      ("onnxruntime", lambda: check_ort(np, onnx, ort, values, epsilon, args.out))):
        norm, residual, receipt = run()
        receipt["residual"] = compare(np, residual, raw["reference-residual"], args.out / (name + "-residual.f16"), 0)
        receipt["normalized"] = compare(np, norm, raw["norm"], args.out / (name + "-normalized.f16"), 1)
        result["frameworks"][name] = receipt
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
