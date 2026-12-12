"""Compare resident vector/short encoders with an independent FP32 reference."""

from argparse import ArgumentParser
from pathlib import Path

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, check_launch, overlaps
from tensor.kl1_encoder.device_check import Arena, activation_input, digest, require
from tensor.kl1_encoder.triple_component import reference, run_native, spans as control_spans
from tensor.kl1_vec7.static_gate import require_arms


CASES = {
    "micro": (1, 64, 1, "ties"),
    "decode": (1, 2048, 1, "real"),
    "decode-padded": (1, 2048, 32, "real"),
    "prefill": (28, 2048, 32, "real"),
    "down": (1, 6144, 3, "synthetic"),
    "wide": (28, 8192, 32, "synthetic"),
    "max": (32, 16384, 32, "synthetic"),
    "ties": (1, 2048, 1, "ties"),
    "ties-wide": (28, 2048, 32, "ties"),
    "zero": (1, 2048, 1, "zero"),
    "invalid": (1, 2048, 1, "nonfinite"),
    "deep": (1, 2048, 1, "deep"),
    "subnormal": (1, 2048, 1, "subnormal"),
    "deep-bound": (1, 2048, 1, "deep-bound"),
}
SPECS = {
    "old-scan": ("k2rt_matrix_scan", 2, 1, "scan"),
    "old-triple": ("k2rt_matrix_encode_triple", 6, 3, "triple"),
    "scan": ("k2rt_matrix_scan_vec", 2, 1, "scan"),
    "vec": ("k2rt_matrix_encode_triple_vec", 6, 3, "triple"),
    "fix": ("k2rt_matrix_encode_triple_vec_fix", 6, 3, "triple"),
    "short": ("k2rt_matrix_encode_triple_short_vec", 5, 2, "short"),
    "cluster": ("k2rt_matrix_encode_triple_cluster_vec", 5, 2, "cluster"),
}


def get_input(root, m, k, source):
    import numpy as np

    if source == "ties":
        i = np.arange(m * k)
        value = ((i // 6) % 127).astype("<f4") + np.float32(0.5)
        value[i % 3 == 1] = np.nextafter(value[i % 3 == 1], np.float32(0))
        value[i % 3 == 2] = np.nextafter(value[i % 3 == 2], np.float32(256))
        value[i % 6 >= 3] *= np.float32(-1)
        value[-1] = np.float32(127)
        return value
    if source == "deep":
        value = activation_input(root, m, k, "synthetic") * np.float32(2.0 ** -106)
        value[0] = np.nextafter(np.float32(0), np.float32(1))
        return value
    if source in ("subnormal", "deep-bound"):
        limit = np.float32(2.0 ** (-127 if source == "subnormal" else -101))
        value = np.clip(activation_input(root, m, k, "synthetic") * np.float32(0.25), -1, 1)
        value *= limit
        value[0] = np.nextafter(np.float32(0), np.float32(1))
        value[-1] = limit
        return value
    return activation_input(root, m, k, source)


def spans(phase, values):
    if phase == "short":
        k, physical = values
        require(0 < k <= 2048 and not k % 64 and 1 <= physical <= 32, "short geometry")
        return (4 * k, physical * k, physical * k, physical * k, 256)
    return control_spans(phase, values)


def prepare(root, label, arm, pd):
    require_arms((arm,))
    m, k, physical, source = CASES[label]
    value = get_input(root, m, k, source)
    arena = Arena(pd)
    x = arena.add(value.tobytes())
    partials = arena.add(b"\xea" * 4096)
    planes = tuple(arena.add(bytes([byte]) * (physical * k)) for byte in (0x93, 0x27, 0xb8))
    meta = arena.add(b"\x88" * 256)
    before = bytes(arena.bytes)
    codes, metadata, stats, status = reference(value, physical * k)
    for slot, contents in zip((*planes, meta), (*codes, metadata), strict=True):
        arena.replace(slot, contents)
    if arm == "short":
        require(m == 1 and k <= 2048, "short fixture not supported")
        operations = ((arm, (x, *planes, meta, k, physical)),)
    else:
        arena.replace(partials, stats)
        name_scan, name_encode = ("old-scan", "old-triple") if arm == "scalar" else ("scan", arm)
        operations = ((name_scan, (x, partials, m * k)), (name_encode, (x, partials, *planes, meta, k, m, physical)))
    after = bytes(arena.bytes)
    commands = []
    for phase, args in operations:
        symbol, ptrs, ints, kind = SPECS[phase]
        signature = Signature(symbol, (), ())
        kernel = Kernel(signature, symbol, (BUFFER,) * ptrs + (U32,) * ints,
                        4, 16, frozenset(), lambda values, kind=kind: spans(kind, values))
        check_launch(Operation(pd, signature, args), kernel, {(pd, 0): len(before)})
        require(not any(overlaps(a, b) for i, a in enumerate(args[:ptrs]) for b in args[i + 1:ptrs]),
                "activation reference storage overlap")
        commands.append((phase, Launch(pd, kernel, args)))
    details = dict(label=label, arm=arm, m=m, k=k, physical=physical, fixture=source, status=status,
                   input_sha256=digest(value.tobytes()), planes_sha256=[digest(code) for code in codes],
                   metadata_sha256=digest(metadata))
    return before, after, arena.whole(), commands, details


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("label", choices=CASES)
    parser.add_argument("arm", choices=("scalar", "vec", "fix", "short", "cluster"))
    parser.add_argument("pd", type=int, choices=(0, 1))
    parser.add_argument("rounds", type=int, choices=range(1, 8))
    parser.add_argument("provider_sha")
    args = parser.parse_args()
    data = prepare(args.root, args.label, args.arm, args.pd)
    run_native(args.root, args.pd, args.rounds, args.provider_sha, *data, image_dir="vec7", event="vec7")


if __name__ == "__main__":
    main()
