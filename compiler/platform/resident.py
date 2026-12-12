"""Synchronous, one-owner binding of k2rt_tensor_api_v1, Linux x86-64."""
import ctypes as C
import json
import time

import torch

from lower import CODES, require

U, I, H, P = C.c_uint32, C.c_int32, C.c_uint64, C.c_void_p
ROWS, REPLICATE = 3, 4


def fields(names, t=H):
    return [(n, t) for n in names.split()]


class PD(C.Structure):
    _fields_ = (fields("pid pd", U)+fields("status sdk", I)+fields(
        "generation stream capacity free_bytes largest_free peak_bytes granted reused "
        "h2d_bytes d2h_bytes h2d_calls d2h_calls launches waits h2d_ns d2h_ns submit_ns wait_ns "
        "last_start_ns last_end_ns"))


class Stats(C.Structure):
    _fields_ = [("pd", PD*2)]+fields("handles storages graphs nodes")+fields("failed reserved", U)


class Info(C.Structure):
    _fields_ = (fields("storage rows cols offset row_stride col_stride")
                +fields("row0 local_rows local_offset", H*2)
                +fields("placement initialized refs is_view", U))


class Node(C.Structure):
    _fields_ = fields("op reserved", U)+fields("x w y")+fields("alpha beta", C.c_float)


def fn(*types):
    return C.CFUNCTYPE(I, *types)


class API(C.Structure):
    _fields_ = fields("major minor bytes reserved", U)+[
        ("open", fn(U, P, P)), ("alloc", fn(P, H, H, U, P)), ("view", P),
        ("upload", fn(P, H, P, H)), ("download", fn(P, H, P, H)),
        ("run", fn(P, U, H, H, H, C.c_float, C.c_float)), ("release", fn(P, P)),
        ("info", fn(P, H, P)), ("stats", fn(P, P)), ("close", fn(P)),
        ("like", fn(P, H, H, P)), ("graph", fn(P, P, U))]


def unpack(o):
    def value(v):
        if isinstance(v, C.Array):
            return [value(x) for x in v]
        if isinstance(v, C.Structure):
            return {key: value(getattr(v, key)) for key, _ in v._fields_}
        return v
    return value(o)


def run(lib, out, ir, tensors, expected, plan, modes=("single", "graph", "graph", "single")):
    require([C.sizeof(x) for x in (API, PD, Stats, Info, Node)] == [112,176,392,112,40], "ABI sizes")
    require(plan["shapes"][len(tensors)-1][0] >= 2, "dual-domain requires at least two rows")
    dll = C.CDLL(str((lib/"libk2rt_tensor.so").resolve()))
    api, ctx, size = API(), P(), U()
    request = (U*5)(1, 0, 0, 0, C.sizeof(api))
    require(dll.k2rt_tensor_get_api(request, C.byref(api), C.byref(size)) == 0 and
            api.major == 1 and api.minor == api.reserved == 0 and size.value == api.bytes == C.sizeof(api),
            "ABI version")

    def stats():
        s = Stats()
        require(api.stats(ctx, C.byref(s)) == 0, "stats")
        return unpack(s)

    def checked(rc, name):
        if rc:
            raise RuntimeError((name, rc, stats() if ctx else None))

    handles, outputs = [], []
    record = dict(bindings=[], runs=[])
    slots = plan["slots"]
    user = len(tensors)-1
    checked(api.open(0, None, C.byref(ctx)), "open")
    try:
        record["start_ns"] = time.monotonic_ns()
        for s, shape in enumerate(plan["shapes"]):
            m, k = (1, *shape) if len(shape)==1 else shape
            h = H()
            if s <= user:
                checked(api.alloc(ctx, m, k, ROWS if s==user else REPLICATE, C.byref(h)), "alloc")
                checked(api.upload(ctx, h, tensors[s].data_ptr(), tensors[s].nbytes), "upload")
            else:
                checked(api.like(ctx, handles[user], k, C.byref(h)), "like")
            handles.append(h)
            info = Info()
            checked(api.info(ctx, h, C.byref(info)), "info")
            require((info.rows, info.cols, info.refs, info.initialized) == (m,k,1,int(s<=user))
                    and info.placement == (REPLICATE if s<user else ROWS)
                    and all(info.local_rows), "placement")
            record["bindings"].append(unpack(info))

        def bind(index):
            return handles[slots[index]].value if index is not None else 0

        nodes = (Node*len(ir["nodes"]))(*(Node(CODES[n["op"]], 0, bind(n["x"]), bind(n["w"]),
                                              bind(n["y"]), 0, 0) for n in ir["nodes"]))
        record["uploaded"] = stats()
        for mode in modes:
            require(mode in ("single", "graph"), "mode")
            dest = torch.empty_like(expected)
            start = time.monotonic_ns()
            if mode == "graph":
                checked(api.graph(ctx, nodes, len(nodes)), "graph")
            else:
                for n in nodes:
                    checked(api.run(ctx, n.op, n.x, n.w, n.y, n.alpha, n.beta), "run")
            end = time.monotonic_ns()
            calculated = stats()
            checked(api.download(ctx, bind(ir["result"]), dest.data_ptr(), dest.nbytes), "download")
            record["runs"].append(dict(mode=mode, begin_ns=start, end_ns=end, calculated=calculated,
                                       downloaded=stats()))
            outputs.append(dest)
        record["end_ns"] = time.monotonic_ns()
        for h in reversed(handles):
            checked(api.release(ctx, C.byref(h)), "release")
            require(not h.value, "handle not consumed")
        record["released"] = stats()
    finally:
        status = api.close(C.byref(ctx))
        require(not ctx and status==0, f"close failed {status}")

    record["closed"] = True
    with (out/"receipts.json").open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2)
    for i, output in enumerate(outputs):
        with (out/f"output{i}.f32").open("xb") as f:
            f.write(bytes(output.contiguous().view(torch.uint8).flatten().tolist()))
    for output in outputs:
        torch.testing.assert_close(output, expected, atol=1e-4, rtol=1e-4)
        require(torch.equal(output.view(torch.int32), outputs[0].view(torch.int32)), "replay mismatch")
    print("PASS", list(modes), "max_abs", (outputs[0]-expected).abs().max().item())
