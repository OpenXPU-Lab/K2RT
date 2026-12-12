"""Independent identity gates and fixtures for archived candidate panel images."""

from io import BytesIO
import struct

from compiler.v04.commands import BUFFER, U32, Kernel, Operation, Signature, View, lower
from compiler.v04.q8_panel import PanelShape, rewrite

from . import archives as a


PREFILL = (2020, "175c1bb7e5b33e3d168e9cf583cff6cf6489f10a597bcdaf0f23df79ed000fb9",
           "d76b1514e6a058c863bcac3df02e13ad86137c4d2c78f114d60a5b32c5968a48")
DECODE = (1900, "b70b3711d3bec57e87703da8f016896c6e60ee567d7eca73df48ff0a6ec692aa",
          "1d74e30fcfa5cd278c9263342b6c95f227a80aca76fbd00a5c4fa1eabe099bee")
RAW = a.CATALOG[a.PREFIX + "gemv_q8"].signature
PANEL = Signature(RAW.operation, RAW.types, ("group32-tile128-q8_0", *RAW.layout[1:]))


def eligible(args):
    n, k, tokens = args[-3:]
    return 0 < n <= 130560 and n % 32 == 0 and 0 < k <= 6144 and k % 1024 == 0 and 1 <= tokens <= 28


def spans(args, decode):
    n, k, tokens = args
    a.require(eligible(args) and (tokens == 1) == decode, "shape does not match the audited panel body")
    return PanelShape(n, k).bytes, 4 * k * tokens, 4 * n * tokens


def variant(decode):
    return Kernel(PANEL, f"k2rt_v03_panel_{int(decode)}", (BUFFER, BUFFER, BUFFER, U32, U32, U32),
                  4, 16, a.FEATURES, lambda args: spans(args, decode))


KERNELS = (variant(False), variant(True))


def load_images(assets):
    root = assets / "panel_build_final"
    images = {}
    for phase, (kernel, pins) in enumerate(zip(KERNELS, (PREFILL, DECODE), strict=True)):
        size, digest, elf_digest = pins
        originals = []
        for build in ("a", "b"):
            payload = a.checked(root / build / f"panel_{phase}.bin", digest)
            elf = a.checked(root / build / f"panel_{phase}.elf", elf_digest)
            a.require(len(payload) == size and len(payload) % 4 == 0 and payload in elf, "invalid panel payload/ELF binding")
            originals.append(payload)
        a.require(originals[0] == originals[1], "independent panel builds do not match")
        images[kernel.symbol] = (dict(sha256=digest, payload_bytes=size, pc=0, elf_sha256=elf_digest), originals[0])
    return images


def compile_ops(ops, capacities):
    return lower(ops, (*a.CATALOG.values(), *KERNELS), capacities, {owner: a.FEATURES for owner, _ in capacities})


def prepare_calls(calls, capacities, phases, mode):
    def enable(index):
        return mode == "both" or mode == phases[index]

    return rewrite(calls, capacities, RAW, PANEL, enable, eligible)


def fixture(owner, mode, guard):
    if mode not in ("prefill", "decode"):
        raise ValueError("choose one panel phase for an isolated component run")
    tokens, n, k = (1 if mode == "decode" else 2), 32, 1024

    def quant(row, block, lane):
        return (row + block + lane) % 7 - 3

    def activation(token, col):
        return ((13 * col + 7 * token) % 19 - 9) * .125

    payload = BytesIO()
    scale = struct.pack("<e", .0625)
    for tile in range(k // 128):
        for row in range(n):
            for block in range(tile * 4, (tile + 1) * 4):
                payload.write(scale)
                payload.write(bytes(quant(row, block, lane) % 256 for lane in range(32)))
    actual_weights = payload.getvalue()
    x = struct.pack(f"<{tokens * k}f", *(activation(t, col) for t in range(tokens) for col in range(k)))
    expected = struct.pack(f"<{tokens * n}f", *(sum((.0625 * quant(row, col // 32, col % 32)) * activation(t, col)
                                                   for col in range(k)) for t in range(tokens) for row in range(n)))
    fixtures = (actual_weights, x, b"\xa5" * len(expected))
    offset, slots, guards = 0, [], []
    for data in fixtures:
        slots.append(View(owner, a.IO, offset, len(data)))
        offset += len(data)
        guards.append(View(owner, a.IO, offset, len(guard)))
        offset += len(guard)
    capacity = {(owner, a.IO): offset - len(guard)}
    command = Operation(owner, PANEL, (*slots, n, k, tokens))
    return capacity, compile_ops((command,), capacity), tuple(zip(slots, fixtures, strict=True)), guards, slots[-1], expected
