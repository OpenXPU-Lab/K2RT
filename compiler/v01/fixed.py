"""Offline handoff from typed SSA to the existing fixed KL1/Stream adapter."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from compiler.import_stream import plan as admit_stream, specialize
from tools.kl1.lower import arithmetic

from .graph import Graph, Node, Tensor, require


SRC = Path(__file__).resolve().parents[2]
OWNER = Path(__file__).resolve().with_name("fixed_owner.c")


def static_handoff(plan, out):
    expected = Graph({"x": Tensor((1, 64), "i8"), "w1": Tensor((64, 64), "i8"),
                      "shift": Tensor((64,), "i8"), "w2": Tensor((32, 64), "i8")},
                     (Node("dot_i8", ("x", "w1"), "acc"), Node("requantize", ("acc", "shift"), "hidden"),
                      Node("dot_i8", ("hidden", "w2"), "scores")), ("scores",), ("w1", "w2", "shift"))
    require(plan.graph == expected, "fixed digit binding requires its exact SSA signature")
    require(tuple(c.op for c in plan.commands) == ("dot_requantize", "dot_i8"), "fixed digit fusion contract")
    stream = out / "digits.stream.mlir"
    src = SRC / "compiler/digits.mlir"
    template = SRC / "tools/kl1/quant.mlir.in"
    with (out / "compile.log").open("wb") as log:
        subprocess.run(["iree-compile", src, "--compile-to=stream", "--iree-hal-target-backends=llvm-cpu",
                        "--iree-opt-data-tiling=false", "-o", stream], check=True, stdout=log, stderr=log)
    reviewed = admit_stream(stream.read_text(encoding="utf-8"))
    scheduled = specialize(reviewed, template.read_text(encoding="utf-8"))
    (out / "reviewed-schedule.mlir.in").write_text(scheduled, encoding="utf-8")
    with (out / "check.log").open("wb") as log:
        subprocess.run([sys.executable, "-B", SRC / "compiler/check_plan.py", stream, template],
                       check=True, stdout=log, stderr=log)
    return {"entry": "existing compiler/import_stream.py fixed digit profile", "mode": "static-only",
            "admission": reviewed, "planned_single_stream_compute_waits": 1,
            "observed_device_dispatches": None, "observed_device_bytes": None,
            "source_sha256": sha256(src.read_bytes()).hexdigest(), "stream_sha256": sha256(stream.read_bytes()).hexdigest()}


def run_cpu_owner(out, lib, payloads, scores, hidden):
    require(sys.platform.startswith("linux") and lib.name == "libk2rt.so" and lib.is_file(), "Linux CPU owner build required")
    require(len(payloads["x"]) % 64 == 0 and len(scores) == 2 * len(payloads["x"]) and
            len(hidden) == len(payloads["x"]), "fixed digit replay rows")
    with TemporaryDirectory(prefix="k2rt-owner-cpu-") as temp:
        tmp = Path(temp)
        llvm = [tmp / f"q{i}.ll" for i in (1, 2)]
        for i, path in enumerate(llvm, 1):
            path.write_text(arithmetic(i).replace("internal void @qproject", f"void @q{i}") + "\n", encoding="ascii")
        executable = tmp / "owner-cpu"
        with (out / "owner-build.log").open("wb") as log:
            objects = [path.with_suffix(".o") for path in llvm]
            for source, obj in zip(llvm, objects):
                subprocess.run(["clang", "-O2", "-Wno-override-module", "-c", source, "-o", obj], check=True,
                               stdout=log, stderr=log)
            subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC / "include",
                            OWNER, *objects, lib, f"-Wl,-rpath,{lib.parent}",
                            "-o", executable], check=True, stdout=log, stderr=log)
        bindings = subprocess.check_output(["ldd", executable], text=True)
        (out / "owner.ldd").write_text(bindings, encoding="utf-8")
        require(str(lib) in bindings and not any(v in bindings.lower() for v in ("xpurt", "xdnn", "xpuapi", "not found")),
                "unsafe or unresolved owner executable dependencies")
        for v in ("w1", "shift", "w2"):
            (tmp / v).write_bytes(payloads[v])
        receipts, all_scores, all_hidden = [], bytearray(), bytearray()
        for start in range(0, len(payloads["x"]), 64):
            row = str(start // 64)
            x, h, y = tmp / (row + "-x"), tmp / (row + "-h"), tmp / (row + "-y")
            x.write_bytes(payloads["x"][start:start+64])
            receipt = subprocess.check_output([executable, x, tmp / "w1", tmp / "shift", tmp / "w2", h, y], text=True)
            receipts.append(json.loads(receipt))
            all_hidden.extend(h.read_bytes())
            all_scores.extend(y.read_bytes())
        require(all_scores == scores and all_hidden == hidden, "Rust-owner fixed digit oracle mismatch")
        (out / "owner-hidden.bin").write_bytes(all_hidden)
        (out / "owner-scores.bin").write_bytes(all_scores)
        return {"status": "pass", "mode": "host-mock", "rows": receipts, "input_rows": len(receipts),
                "owner_sha256": sha256(lib.read_bytes()).hexdigest(), "binary_sha256": sha256(executable.read_bytes()).hexdigest(),
                "device_execution": False, "logical_signed_i8_macs": len(receipts) * (64 * 64 + 32 * 64)}
