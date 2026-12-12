"""Explicit W8A16 lease/ABI smoke. Requires an admitted single-owner window for --pd."""
import argparse
import ctypes as c
import json
import pathlib
import numpy as np

P, I, U = c.c_void_p, c.c_int, c.c_uint64
NAMES = ("owner generation stream capacity free_bytes largest_free pinned_bytes deferred_bytes "
         "peak_bytes requests granted reused resident_hits backing_allocs h2d_bytes d2h_bytes").split()


class Stats(c.Structure):
    _fields_ = ([(k, U) for k in NAMES] + [("pd", c.c_uint32), ("failed", c.c_uint32)]
                + [(k, U) for k in ("uploads weight_bytes linear gated submit_ns wait_ns waits "
                                     "upload_calls download_calls upload_ns download_ns").split()])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("lib", type=pathlib.Path)
    p.add_argument("--pd", type=int, required=True, choices=[0, 1])
    p.add_argument("--mock", action="store_true")
    a = p.parse_args()
    lib = c.CDLL(str(a.lib.resolve(strict=True)))
    if a.mock != hasattr(lib, "k2rt_mock_only"):
        raise ValueError("incorrect library for the chosen mode")
    ctx = P()

    def bind(name, *args):
        f = getattr(lib, "k2rt_w8_" + name + "_v1")
        f.argtypes, f.restype = list(args), I
        return f

    def check(rc):
        if rc:
            raise RuntimeError(f"backend status {rc}")

    def stats():
        result = Stats()
        check(bind("stats_get", P, c.POINTER(Stats))(ctx, c.byref(result)))
        return {k: getattr(result, k) for k, _ in result._fields_}

    k, n = (128, 192) if a.mock else (2048, 6144)
    check(bind("open", c.POINTER(P), I, I, U)(c.byref(ctx), 0, a.pd, 128 << 20))
    put = bind("weight", P, I, P, P, I, I)
    fc = bind("linear", P, I, P, P, I, I, I)
    gated = bind("gated", P, I, I, P, P, I, I, I)
    raw = lambda x: x.ctypes.data
    try:
        # Exercise the same two fresh-context warmups as the vLLM shim.
        warm_w = np.zeros((128, 896), np.int8)
        warm_mx = np.ones(128, np.float32)
        warm_x = np.zeros((1, 896), np.float16)
        warm_y = np.full((1, 128), np.nan, np.float16)
        check(put(ctx, 99, raw(warm_w), raw(warm_mx), 128, 896))
        for _ in range(2):
            check(fc(ctx, 99, raw(warm_x), raw(warm_y), 1, 128, 896))
        if not (warm_y == 0).all():
            raise ValueError("warmup mismatch")
        check(bind("evict", P, I)(ctx, 99))
        for wid, rows, cols in [(1, 2*n, k), (2, k, n)]:
            w = np.zeros((rows, cols), np.int8)
            j = np.arange(rows)
            w[j, (j % n) % cols] = 127
            mx = np.where(j % 2, 0.5, 1.0).astype(np.float32)
            check(put(ctx, wid, raw(w), raw(mx), rows, cols))
        for m in ([1, 1, 8, 65, 512, 1] if a.mock else [1, 1, 8, 1]):
            x = np.ones((m, k), np.float16)
            x[1::2] = 0.5
            y = np.full((m, 2*n), np.nan, np.float16)
            check(fc(ctx, 1, raw(x), raw(y), m, 2*n, k))
            ref = np.repeat(x[:, :1], 2*n, axis=1)
            ref[:, 1::2] *= 0.5
            error = np.max(np.abs(y - ref))
            if not np.isfinite(error) or error > (0 if a.mock else 0.01):
                raise ValueError(f"invalid FC {error}")
            if m <= 64:
                z = np.full((m, k), np.nan, np.float16)
                check(gated(ctx, 1, 2, raw(x), raw(z), m, k, n))
                r = ref[:, :k].astype(np.float32)
                exact = ((r / (1 + np.exp(-r))).astype(np.float16) * r).astype(np.float16)
                exact[:, 1::2] *= 0.5
                diff = np.max(np.abs(z-exact))
                if not np.isfinite(diff) or diff > (0.0005 if a.mock else 0.02):
                    raise ValueError(f"invalid gated {diff}")
            else:
                diff = None
            print(json.dumps(dict(mock=a.mock, m=m, n=n, k=k, fc_abs=float(error),
                                  gated_abs=None if diff is None else float(diff), stats=stats())),
                  flush=True)
        before = stats()
        if before["uploads"] != 3 or before["backing_allocs"] != 1 or before["failed"]:
            raise ValueError("unexpected allocation stats")
        if a.mock:
            sentinel = np.full_like(y, np.nan)
            if not fc(ctx, 1, raw(x), raw(sentinel), 1, n, k) or not np.isnan(sentinel).all():
                raise ValueError("wrong-shape call succeeded")
    finally:
        check(bind("close", c.POINTER(P))(c.byref(ctx)))
        if ctx.value:
            raise RuntimeError("owner retained")
    print("W8A16_COMPONENT_OK", flush=True)


if __name__ == "__main__":
    main()
