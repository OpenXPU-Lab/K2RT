"""Adversarial exported graphs, odd dimensions, and worker fault injection."""
import os

import torch

from lower import allocate, lower, require, stablehlo
from oracle import compile_cpu
from resident import run


class Tail(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.left = torch.nn.Linear(17,11)
        self.right = torch.nn.Linear(11,17)
        self.extra = torch.nn.Parameter(torch.randn(1,17))

    def forward(self, x):
        y = self.left(x).relu()
        return self.extra + (self.right(y) + x)


class Lambda(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


@torch.no_grad()
def suite(lib, out):
    require(b"MOCK free" in (lib/"k2rt-tensor-worker").read_bytes(), "requires mock worker")
    torch.manual_seed(162)
    x = torch.randn(7,17)
    net = Tail().eval()
    export = lambda model, arg, dyn=None: torch.export.export(model, (arg,), strict=False, dynamic_shapes=dyn)
    ep = export(net,x)
    ir,tensors = lower(ep,x)
    plan = allocate(ir)
    root = out/"tail"
    root.mkdir()
    (root/"model.mlir").write_text(stablehlo(ir))
    expected = net(x)
    expected.numpy().tofile(root/"reference.f32")
    compile_cpu(root, tensors, expected)
    run(lib, root, ir, tensors, expected, plan)
    rejected = {}
    for key,program,arg in (
        ("bad-shape", ep, x[:-1]),
        ("dtype", ep, x.double()),
        ("offset", ep, torch.randn(8,17)[1:]),
        ("stride", ep, torch.randn(17,7).t()),
        ("dynamic", export(net,x,({0:torch.export.Dim("batch",min=2,max=12)},)), x),
        ("unary", export(Lambda(torch.sin),x), x),
        ("scalar", export(Lambda(lambda a:a*3),x), x),
        ("alpha", export(Lambda(lambda a:torch.add(a,a,alpha=2)),x), x),
        ("outputs", export(Lambda(lambda a:(a.relu(),a+a)),x), x),
        ("nodes", export(torch.nn.Sequential(*(torch.nn.ReLU() for _ in range(65))),x), x),
        ("broadcast", export(Lambda(lambda a:a+a[:1]),x), x)):
        try:
            lower(program,arg)
        except ValueError as exc:
            rejected[key]=str(exc)
        else:
            raise AssertionError(key)
    faults = {}
    for name, code in (("second",83),("submit",84),("wait",85),("copy",86)):
        dest = out/name
        dest.mkdir()
        os.environ.update(K2RT_MOCK_PD1_ONLY="1", K2RT_MOCK_FAIL=name)
        try:
            run(lib,dest,ir,tensors,expected,plan,("graph",))
        except ValueError as exc:
            require(str(exc)=="close failed -7" and isinstance(exc.__context__, RuntimeError),
                    "unexpected owner close")
            _,rc,s = exc.__context__.args[0]
            require(rc==-6 and s["failed"] and s["pd"][1]["sdk"]==code and not list(dest.iterdir()),
                    "unexpected SDK failure")
            faults[name]=s
        else:
            raise AssertionError(name)
        finally:
            del os.environ["K2RT_MOCK_PD1_ONLY"],os.environ["K2RT_MOCK_FAIL"]
    return dict(rejected=rejected, faults=faults, tail=dict(ir=ir,allocation=plan))
