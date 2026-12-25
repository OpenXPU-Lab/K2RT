# SPDX-License-Identifier: Apache-2.0
"""Static KL1 provider records for the compiler. Never load a DSO or choose a price.

The evidence describes an existing binary, not any future rebuild. The registry
still has to verify installation, owner, contract, exact call and qualification.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

_RUNTIME = Path(__file__).resolve().parents[1]
# Legacy callers still open this file by path in an isolated interpreter.
if not __package__:
    sys.path.insert(0, str(_RUNTIME.parent))
try:
    from runtime.kl1 import stack_profile
    from runtime.dense_q4 import build_stack
finally:
    if not __package__:
        sys.path.pop(0)

_READER = _RUNTIME / "dense_q4/build_stack.py"
if Path(getattr(build_stack, "__file__", None) or "").resolve() != _READER:
    raise ValueError("unexpected Stack reader source")
build_stack.require_source(build_stack, _READER)
build_stack.require_source(stack_profile, _RUNTIME / "kl1/stack_profile.py")
registry_shape = stack_profile.registry_shape

_I32 = 2**31 - 1
_POS = (1, _I32, 1)
_MATRIX = ((0, 1, _I32), (1, 2, _I32), (0, 2, _I32))
_KV = "runtime/kv_cache/kl1/"
_DENSE = "runtime/dense_q4/"
_LINKS = {
    "guarded": {
        "short": "a2a0f638303bab4eeefeba2c291670b91dcb43b80cc0501e343c89ba78c683e5",
        "long": "8bb419afddf9a24fa74abee61f038c6f4502b0bdacb9368b148a29ebe10935b7",
    },
    "guarded-release": {
        "short": "e56f457fbd324a90269945f357ce98554feba72cf93a347ce0b7075103b69077",
        "long": "f347abb3c89675be70e15ebefc1cdd87a7d18fe334679b7cc289302c352f44bc",
    },
    "model-terminal": {
        "short": "4e0aa8db8d0bc8426fe35175486e9bac15be9ec62fbc2c7caae2a8e5fafb70a9",
        "long": "8a55e6d39497db31586d64fb6bc6b503cc92b7dbca8e61f0f83bdbbb598bd58e",
    },
    "18c6eb3": {
        "short": "f5b6cad6605b6911b6b49c01fa15b19c0bc7e8732a12dd902573675004a20c9a",
        "long": "6e7c7e4549c1f80974eb5301b003700d87c53df89908472670e7612b381f390c",
    },
}


def _shape(axes, bounds, validator, allowed=(), products=()):
    return dict(axes=tuple(axes.split()), bounds=bounds, validator=validator,
                allowed=allowed, products=products)


def supports(row, shape):
    """Check integer geometry only, with zero wildcards in the whitelist."""
    c = row["constraints"]
    if type(shape) not in (tuple, list) or len(shape) != len(c["axes"]):
        return False
    for x, (lo, hi, step) in zip(shape, c["bounds"], strict=True):
        if type(x) is not int or x < lo or x > hi or x % step:
            return False
    if any(shape[i] * shape[j] > limit for i, j, limit in c["products"]):
        return False
    return not c["allowed"] or any(
        all(not a or a == x for a, x in zip(pattern, shape, strict=True))
        for pattern in c["allowed"])


def _row(impl_id, family, op, contract, constraints, abi, entry, header, source,
         build, artifact, *, state="candidate", artifact_kind="dso",
         artifact_sha256=None, evidence=None, proof_sha256=None, dependencies=(),
         version="1.0", scope="operator", selector=None, dtype="f32"):
    return dict(impl_id="kl1." + impl_id, family=family, op=op, contract=contract,
                dtype=dtype, constraints=constraints, abi=abi, entry=entry, version=version,
                selector=selector, header=header, source=source, build=build,
                artifact=artifact, artifact_kind=artifact_kind, state=state,
                artifact_sha256=artifact_sha256, dependencies=dependencies, scope=scope,
                evidence=evidence, proof_sha256=proof_sha256, price_eligible=False)


def _general():
    # Each local Tensor shard must satisfy the SDK index bound. For sharded
    # tensors pass the real local rows, then let Card::graph check placement.
    for op in ("relu", "add", "mul", "scale", "sum_last", "softmax_last",
               "transpose", "mm", "linear", "pack", "silu", "gelu", "bias"):
        matrix = op in ("mm", "linear")
        shape = _shape("m k n" if matrix else "m k", (_POS,) * (3 if matrix else 2),
                       "runtime/resident/graph.inc#Card::graph",
                       products=_MATRIX if matrix else _MATRIX[:1])
        yield _row("tensor." + op, "general", op, "xdnn-f32-" + op, shape,
                   "k2rt_tensor_get_api", "run", "include/k2rt_tensor.h",
                   "runtime/resident/card.cpp", "runtime/resident/build.sh",
                   "libk2rt_tensor.so", selector="K2RT_TENSOR_" + op.upper())
    yield _row("pool.fc_i8", "general", "linear", "xdnn-i8-i8-f32-max4",
               _shape("m k n", (_POS,) * 3, "runtime/pool_compute.rs#resolve", products=_MATRIX),
               "k2rt_pool_compute_get_api", "fc_i8", "include/k2rt_pool_compute.h",
               "runtime/pool_compute.rs", "runtime/pool_compute/build.sh", "libk2rt.so", dtype="i8,i8->f32")


def _w8():
    # Physical (already padded) dimensions of the registered weight IDs.
    # The gated first weight has 2*n rows, the second is [k,n].
    for gated in (False, True):
        op = "gated" if gated else "linear"
        symbol = f"k2rt_w8_{op}_v1"
        extent = ((1, 64 if gated else 512, 1), (64, 65536, 64),
                  (64, 65536 if gated else 262144, 64))
        shape = _shape("m k n", extent, "tensor/xdnn/w8a16/session.cpp#k2rt_w8_session::run",
                       products=((1, 2, _I32 // (2 if gated else 1)),))
        yield _row("w8." + op, "llm", op, "xdnn-w8a16-device-correction-" + op, shape,
                   symbol, symbol, "include/k2rt_w8a16.h", "tensor/xdnn/w8a16/session.cpp",
                   "runtime/kl1/w8a16/build.sh", "libk2rt-vllm.so", version="direct",
                   scope="subgraph" if gated else "operator", dtype="i8,f16->f16")


def _vision():
    # The first artifact is an application DSO. Its historical receipt covers
    # the whole JPEG request, not an independent timing for vision_run.
    loc = "runtime/kl1/vision/"
    yield _row("vision.resnet50", "vision", "resnet50", "fp32-nchw-xdnn-int16-separate-residual",
               _shape("batch c h w", ((1, 1, 1), (3, 3, 1), (224, 224, 1), (224, 224, 1)),
                      loc + "resnet50.cpp#Session::run"),
               "vision_run", "vision_run", loc + "resnet50.cpp", loc + "resnet50.cpp",
               loc + "build.sh", "libk2rt_resnet50.so", version="direct", state="device",
               artifact_sha256="056b53afb05499866493d72800d521bec66537c8e0696cc3bf4d9a66ccc211b1",
               evidence="examples/vision13/recorded-pd0-overlap.json",
               proof_sha256="adc3e56232b7a55e4c9c0e1d86923cf2f9a5b1e7271df3785a46ab89d09755a2",
               dependencies=(("libk2rt.so", "0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f"),
                             ("libk2rt_native_arena.so", "9298fb23bc63f43260f110ff648b3358248e45893cceaee36fcbb4c564b249c8")),
               scope="model")
    # This existing standalone process is not an in-process Tensor callback.
    loc = "frameworks/conv/"
    yield _row("vision.conv3x3", "vision", "conv2d", "w8a8-nchw-k3-s1-p1-bias",
               _shape("batch c o h w", ((1, 1, 1), (32, 320, 32), (32, 320, 32),
                                         (1, 64, 1), (1, 64, 1)), loc + "conv.cpp#dimension"),
               "main", "full", loc + "conv.cpp", loc + "conv.cpp", loc + "build.sh",
               "k2rt-conv", version="cli", artifact_kind="executable")


def _link(width, revision):
    # A closed link record, never the identity of an arbitrary rebuild.
    if type(revision) is not str or width not in _LINKS.get(revision, {}):
        raise ValueError("unknown Stack build revision")
    name = f"evidence/{revision}-{width}.json"
    raw = (Path(__file__).resolve().parent / name).read_bytes()
    if sha256(raw).hexdigest() != _LINKS[revision][width]:
        raise ValueError("unrecognized Stack link evidence")
    return _link_record(json.loads(raw), "runtime/kl1/" + name, _LINKS[revision][width])


def _link_record(b, evidence, pin):
    sdk = b["sdk"]
    return dict(state="linked", artifact="libk2rt_dense_q4.so", artifact_sha256=b["dense"],
                evidence=evidence, proof_sha256=pin,
                dependencies=(("libk2rt.so", b["rust"]), ("libkunlunk200.so.0", sdk["common"]),
                              ("libxpurt.so.1", sdk["xre"]), ("libxpuapi.so", sdk["xdnn"]),
                              ("image_manifest", b["image_manifest"])))


def _stack(width, link):
    q4 = _shape("m k n", ((1, 4096, 1), (32, 16384, 32), (1, 32000, 1)),
                _DENSE + "dense_q4.cpp#plan_device_impl")
    suffix = "" if width == "short" else ".long"
    build = _DENSE + "build.sh"
    yield _row("dense.q4" + suffix, "llm", "linear", "common-q4_0-f32-device", q4,
               "k2rt_dense_q4_get_api", "run_device", _DENSE + "k2rt_dense_q4.h",
               _DENSE + "dense_q4.cpp", build, version="1.2", dtype="q4_0,f32->f32", **link)
    for impl, op, entry, contract, header, src, validate in (
        ("flash.row58", "attention", "run", "row58-v2", "include/k2rt_flash.h",
         _DENSE + "flash/flash59.inc", "flash59_prepare"),
        ("kv", "kv_append", "layer", "causal-one-sequence", _KV + "k2rt_kv_session.h",
         _KV + "session.inc", "kv60_plan"),
        ("gqa", "qkv_rope", "project", "q4_0-adjacent-rope", _KV + "k2rt_gqa.h",
         _KV + "project60.inc", "resolve_layer"),
        ("block", "decoder_block", "run", "q4_0-rms-glu", _KV + "k2rt_block.h",
         _KV + "block61.inc", "block_plan"),
        ("stack", "decoder_stack", "run_io", "q4_0-rms-glu-io", _KV + "k2rt_stack.h",
         _KV + "stack62.inc", "stack_plan"),
    ):
        # Flash.operation derives dtype from the descriptors. For KV, index the
        # all-F32 append profile only. K and V become binary16 in the session.
        dtype = {"flash.row58": None, "kv": "f32,f32,f32->f32",
                 "stack": "q4_0,f32->stack"}.get(impl, "q4_0,f32->f32")
        extended = impl in ("block", "stack")
        rows, allowed = registry_shape(width, extended)
        bounds = (_POS, _POS, _POS, rows, _POS)
        shape = _shape("d h hk m s f" if extended else "d h hk m s",
                       bounds + (_POS,) if extended else bounds, src + "#" + validate, allowed)
        yield _row(impl + "." + width, "llm", op, contract, shape,
                   "k2rt_" + impl.split(".")[0] + "_get_api", entry, header, src, build,
                   version="1.3" if impl == "stack" else "1.0", dtype=dtype,
                   scope="subgraph" if extended or impl == "gqa" else "operator", **link)


def _historical():
    # Old host-input Dense 1.0 work. Each row binds one closed baseline at its
    # exact geometry. The other arms and their timing are not price records.
    for m, n, proof in (
        (128, 5632, "c613869a2d5ed3b9874ae6a0ddd699d12ff880d00d68c314324f61a8841a8204"),
        (128, 6144, "c2c513eff1c7b259a35f055d3cbb56c4de70e729628dacffa2cfb03133ab358b"),
        (512, 6144, "824c75d3624e389701c89b2f42230f48cf13857fbe74a3158ba5bfcc54de4dbd"),
    ):
        yield _row(f"v7.host.m{m}n{n}", "llm", "linear", "q4_0-v7-f32-mode2-ordered",
                   _shape("m k n", (_POS,) * 3, _DENSE + "native55.cpp#main", ((m, 2048, n),)),
                   "k2rt_dense_q4_get_api", "run", _DENSE + "k2rt_dense_q4.h",
                   _DENSE + "native55.cpp", _DENSE + "build.sh", "libk2rt_dense_q4.so",
                   state="device", dtype="q4_0,f32->f32",
                   artifact_sha256="e8adb568d742de953b3f9a7963a38ccdd6b457e7f02a2cacf56da135ae855720",
                   evidence=f"runtime/kl1/evidence/native-{n}m{m}.json", proof_sha256=proof,
                   dependencies=(("libk2rt.so", "0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f"),
                                 ("libkunlunk200.so.0", "251c447437c1713ce8fcffe3dbb667b5d75960eff6a686ce98ce0e0a869a8d1e"),
                                 ("native55", "cbc76a27e661cbcdf1ba6e86512c6105344ed35161aca17cbcce2730558cbbc3")))


def stack_inventory(build, *, expected_sha256):
    """Linked entries from one approved package. Its evidence path is package relative.

    Supply the expected SHA from an independently trusted bundle, never from
    untrusted build bytes. No CLI, installation or device approval is inferred.
    """
    doc = build_stack.read_stack_build(build, expected_sha256=expected_sha256)
    return tuple(_stack(doc["width"], _link_record(doc, "build.json", expected_sha256)))


def inventory(*, revision="guarded"):
    """Return fresh provider metadata, with no access to examples or device files."""
    entries = (row for width in ("short", "long")
               for row in _stack(width, _link(width, revision)))
    return (*_general(), *_vision(), *_w8(), *entries, *_historical())
