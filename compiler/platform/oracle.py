"""Independent CPU IREE compilation and execution, optional offline dependency."""
from collections import Counter
from hashlib import sha256
import json
import subprocess

from iree.compiler import ir
import iree.runtime as rt
import torch


def histogram(path):
    counts = Counter()

    def visit(op):
        counts[op.operation.name] += 1
        for region in op.operation.regions:
            for block in region.blocks:
                for child in block.operations:
                    visit(child)

    with ir.Context():
        mod = ir.Module.parse(path.read_bytes())
        mod.operation.verify()
        visit(mod)
    return dict(sorted(counts.items()))


def compile_cpu(out, tensors, expected):
    source = out/"model.mlir"
    stream, vmfb = out/"stream.mlir", out/"cpu.vmfb"
    args = ["iree-compile", "--iree-hal-target-backends=llvm-cpu", "--iree-opt-data-tiling=false",
            "--iree-llvmcpu-target-cpu=generic"]
    subprocess.run([*args, source, "--iree-input-type=stablehlo", "--compile-to=stream", "-o", stream], check=True)
    subprocess.run([*args, stream, "--compile-from=stream", "-o", vmfb], check=True)
    cfg = rt.Config("local-sync")
    vm = rt.VmModule.mmap(cfg.vm_instance, str(vmfb))
    context = rt.SystemContext(vm_modules=[vm], config=cfg)
    f = context.modules[vm.name]["forward"]
    a = f(*(rt.asdevicearray(cfg.device, t.numpy()) for t in tensors)).to_host().copy()
    actual = torch.from_numpy(a)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    a.tofile(out/"iree.f32")
    record = dict(target="llvm-cpu local-sync", compiler=subprocess.check_output(["iree-compile","--version"],text=True),
                  version=1, elements=a.size, max_abs=(actual-expected).abs().max().item(),
                  source_ops=histogram(source), stream_ops=histogram(stream),
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in
                          (source,stream,vmfb,out/"iree.f32",out/"reference.f32")})
    (out/"iree.json").write_text(json.dumps(record, indent=2)+"\n")
    print("PASS IREE CPU", a.size, record["max_abs"])
