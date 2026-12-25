"""Exercise real PyTorch dispatch, with an explicitly selected K2RT installation."""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import sys

import torch
from check import register

op = torch.ops.k2rt_storage
dev = "kunlun:0"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def snapshot():
    d = op.resident_stats()
    for key in ("failed", "release_error", "0.status", "0.sdk", "1.status", "1.sdk"):
        require(d[key] == 0, "owner failure " + key)
    return d


def total(d, key):
    return sum(d[str(i)+"."+key] for i in range(2))


def check_receipts(report, inputs, outputs, counts):
    before, after, end = [report[k] for k in ("uploaded", "calculated", "downloaded")]
    for index in ("0.", "1."):
        for name in ("pid", "stream", "generation"):
            key = index + name
            require(before[key] == after[key] == end[key] != 0, "changed " + key)
    require(before["nodes"] == 0, "unexpected initial calculation")
    for data in (before, after, end):
        require(total(data, "h2d_bytes") == inputs, "unexpected upload")
        require(total(data, "d2h_bytes") == (outputs if data is end else 0), "unexpected download")
    require(total(after, "d2h_calls") == 0 and total(end, "d2h_calls") == 1, "read count")
    for data in (after, end):
        require({k[3:]: v for k, v in data.items() if k.startswith("op.") and v} == counts, "op counts")
        require(data["nodes"] == data["graphs"] == total(data, "launches") ==
                total(data, "waits") == sum(counts.values()), "owner counts")


def finish(report, path):
    gc.collect()
    data = report["released"] = snapshot()
    require(data["handles"] == data["storages"] == 0, "leaked resident handle")
    for p in ("0.", "1."):
        require(data[p+"capacity"] == data[p+"free_bytes"], "unreleased lease")
    op.close()
    report["closed"] = True
    with path.open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)


def rejected(report, name, fn):
    try:
        fn()
    except (RuntimeError, NotImplementedError) as exc:
        report.setdefault("rejected", {})[name] = str(exc).splitlines()[0]
        return
    raise RuntimeError("unsupported operation succeeded " + name)


@torch.no_grad()
def chain(report):
    a = (torch.arange(64*128).float().reshape(64, 128) % 17 - 8) / 16
    b = a.flip([1])
    w = (torch.arange(128*256).float().reshape(128, 256) % 11 - 5) / 32
    bias = torch.arange(256).float() / 512
    expected = ((a+b).relu().mm(w) + bias).softmax(-1)
    x, y, weight, z = [t.to(dev) for t in (a, b, w, bias)]
    report["uploaded"] = snapshot()
    h = (x.view(2, 32, 128) + y.view(2, 32, 128)).relu().view(-1, 128)
    out = (torch.mm(h, weight) + z).softmax(dim=-1)
    require(str(out.device) == dev and out.dtype == torch.float32, "placement")
    report["calculated"] = snapshot()
    result = out.cpu()
    report["downloaded"] = snapshot()
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    report["max_abs"] = float((result-expected).abs().max())
    check_receipts(report, sum(t.nbytes for t in (a,b,w,bias)), result.nbytes,
                   dict(add=1, relu=1, mm=1, bias=1, softmax=1))


@torch.no_grad()
def controls(report):
    a = torch.arange(64*128).float().reshape(64, 128) / 1024
    x = a.to(dev)
    rejected(report, "live", op.close)
    rejected(report, "mixed", lambda: x+a)
    rejected(report, "nonstrided", lambda: x.t().relu())
    rejected(report, "alpha", lambda: torch.add(x, x, alpha=2))
    rejected(report, "wrong-axis", lambda: x.softmax(0))
    rejected(report, "unregistered", lambda: torch.sin(x))
    rejected(report, "dtype-cast", lambda: x.to(torch.int32))
    rejected(report, "bad-view", lambda: x.as_strided((64, 128),(128,1),1))
    rejected(report, "partial-write", lambda: x[1:].copy_(a[1:]))
    rejected(report, "nonblocking", lambda: a.to(dev, non_blocking=True))
    rejected(report, "device", lambda: a.to("kunlun:1"))
    rejected(report, "noncontiguous-upload", lambda: a.t().to(dev))
    rejected(report, "uninitialized", lambda: torch.empty_like(x).relu())
    rejected(report, "invalid-mm", lambda: torch.mm(x,x))
    rejected(report, "zero-elements", lambda: torch.empty(0, device=dev))
    report["negative"] = snapshot()
    require(report["negative"]["nodes"] == total(report["negative"], "d2h_bytes") == 0, "fallback")
    require(total(report["negative"], "h2d_bytes") == a.nbytes, "unexpected negative upload")
    narrow = x[1:-1]
    view = x[1:-1, 2::2]
    require(view.untyped_storage().data_ptr() == x.untyped_storage().data_ptr(), "view copied")
    del x
    torch.testing.assert_close(narrow.cpu(), a[1:-1], atol=0, rtol=0)
    torch.testing.assert_close(view.contiguous().cpu(), a[1:-1, 2::2], atol=0, rtol=0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: narrow.relu().cpu(), range(4)))
    for result in results:
        torch.testing.assert_close(result, a[1:-1].relu(), atol=0, rtol=0)
    weight = a[:32].clone()
    b = a[0, :32].clone()
    actual = torch.nn.functional.linear(narrow, weight.to(dev), b.to(dev))
    torch.testing.assert_close(actual.cpu(), torch.nn.functional.linear(a[1:-1],weight,b))
    report["positive"] = snapshot()


if __name__ == "__main__":
    plugin, out = map(Path, sys.argv[1:])
    register(plugin)
    for fn in (chain, controls):
        report = {"torch": str(torch.__version__)}
        fn(report)
        finish(report, out / (fn.__name__+".json"))
        print("PASS resident", fn.__name__)

