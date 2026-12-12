# SPDX-License-Identifier: Apache-2.0
"""Load the community CPU Q4_0 packer for K2RT's existing ordered provider."""

from argparse import ArgumentParser
import ctypes as c
from hashlib import sha256, shake_256
import json
from math import isfinite
from pathlib import Path

from compiler.v04.packed_graph import compile_card
from compiler.v04.packed_math import F16, WeightShard, Weights, pack_activation_codes, prepare_weights
from tensor.kl1_flow9.contract import K_GROUP, N_ALIGN, N_MAX, formats, group_count


DEVICE_CASES = (("gemv", 1, 256, 512, 18), ("gemm", 4, 128, 256, 18), ("gemm-tail", 8, 256, 257, 19))
DEVICE_ORDER = ("k2rt", "community", "community", "k2rt")
DEVICE_SAMPLES = 3


class CommunityQ4:
    """Direct Q4_0 CPU packing for finite, unmodified FP16 weight scales."""

    def __init__(self, library, digest):
        library = Path(library).resolve(strict=True)
        if sha256(library.read_bytes()).hexdigest() != digest:
            raise ValueError("community Q4 adapter library identity")
        self.lib = c.CDLL(str(library))
        self._size = self.lib.k2rt_reuse13_q4_size
        self._size.argtypes = (c.c_int, c.c_int)
        self._size.restype = c.c_size_t
        self._pack = self.lib.k2rt_reuse13_q4_pack
        self._pack.argtypes = (c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_int, c.c_int)
        self._pack.restype = c.c_int

    def weights(self, raw, n, k, mode, *, max_n=N_MAX):
        groups = group_count(k, mode)
        if (formats(mode)[1] != 4 or type(n) is not int or not 0 < n < 1 << 32
                or type(max_n) is not int or not N_ALIGN <= max_n <= N_MAX or max_n % N_ALIGN):
            raise ValueError("community adapter requires the ordered Q4_0 layout")
        if not isinstance(raw, bytes) or len(raw) != n * groups * 18:
            raise ValueError("community Q4_0 input extent")
        shards = []
        for start in range(0, n, max_n):
            count = min(max_n, n - start)
            community_n = (count + K_GROUP - 1) // K_GROUP * K_GROUP
            physical_n = (count + N_ALIGN - 1) // N_ALIGN * N_ALIGN
            weights_bytes = community_n * groups * 16
            scales_bytes = community_n * groups * 2
            source = raw[start * groups * 18:(start + count) * groups * 18]
            size = self._size(k, count)
            scales_padded = (scales_bytes + 255) & ~255
            if size != weights_bytes + scales_padded:
                raise ValueError("community Q4 packed layout or alignment mismatch")
            target = c.create_string_buffer(size)
            if self._pack(target, size, source, len(source), k, count) != 1:
                raise ValueError("community Q4 pack rejected the source")
            panels = target.raw
            scales = panels[weights_bytes:weights_bytes + scales_bytes]
            if not all(isfinite(scale) for (scale,) in F16.iter_unpack(scales)):
                raise ValueError("non-finite Q4_0 block scale")
            if any(panels[weights_bytes + scales_bytes:]):
                raise ValueError("unexpected data in the community scale alignment tail")
            shards.append(WeightShard(start, count, physical_n,
                                      panels[:weights_bytes].ljust(physical_n * groups * 16, b"\0"),
                                      scales.ljust(physical_n * groups * 2, b"\0")))
        return Weights(n, k, mode, (1.0,) * groups, tuple(shards), "f16")


def fixture(n, k):
    blocks = n * (k // K_GROUP)
    raw = bytearray(shake_256(f"k2rt-q4-reuse:{n}:{k}".encode()).digest(blocks * 18))
    factors = tuple(F16.pack(scale) for scale in (0.0, -0.0, 2**-24, -0.25, 0.125, 1.0, 4.0, 65504.0))
    for index in range(blocks):
        raw[index * 18:index * 18 + 2] = factors[index % len(factors)]
    return bytes(raw)


def device_fixture(m, k, n, mode):
    """Return GGML Q4_0 blocks and signed codes for the hardware comparison."""
    blocks = n * (k // K_GROUP)
    raw = bytearray(shake_256(f"k2rt-q4-device:{m}:{k}:{n}:{mode}".encode()).digest(blocks * 18))
    scales = tuple(F16.pack(value) for value in (0.03125, 0.125, 0.25, 0.5))
    for i in range(blocks):
        raw[i * 18:i * 18 + 2] = scales[i % len(scales)]
    signed_range = 8 if mode == 19 else 24
    x = shake_256(f"k2rt-q4-input:{m}:{k}:{n}:{mode}".encode()).digest(m * k)
    return bytes(raw), bytes((value % (2 * signed_range) - signed_range) & 255 for value in x)


def verify(library):
    shapes = ((1, 32, 1, 18), (1, 32, 33, 19), (4, 64, 256, 18),
              (1, 512, 1025, 18), (1, 2048, 4096, 18), (1, 128, 4097, 19))
    reports = []
    for m, k, n, mode in shapes:
        raw = fixture(n, k)
        reuse = library.weights(raw, n, k, mode)
        reference = prepare_weights(raw, n, k, mode, use_numpy=False)
        if reuse != reference:
            raise ValueError(f"community codes or scale bytes differ at M={m} K={k} N={n}")
        activations = pack_activation_codes(bytes(m * k), m, k, mode, layout="compact")
        actual = compile_card(activations, (reuse,), (0, 1), objective="request")
        control = compile_card(activations, (reference,), (0, 1), objective="request")
        if actual != control:
            raise ValueError("community input changed the existing K2RT provider graph")
        reports.append(dict(shape=[m, k, n], mode=mode, weight_bytes=sum(len(s.w) for s in reuse.shards),
                            scale_bytes=sum(len(s.scales) for s in reuse.shards),
                            codes_sha256=[sha256(s.w).hexdigest() for s in reuse.shards],
                            scales_sha256=[sha256(s.scales).hexdigest() for s in reuse.shards],
                            provider_domains=[domain.owner for domain in actual],
                            provider_launches=sum(len(domain.commands) - 1 for domain in actual)))
    corrupt = bytearray(fixture(1, 32))
    corrupt[:2] = b"\x00\x7c"
    rejected = 0
    for args in ((bytes(corrupt), 1, 32, 18), (b"\0", 1, 32, 18), (fixture(1, 32), 1, 32, 16)):
        try:
            library.weights(*args)
        except ValueError:
            rejected += 1
        else:
            raise ValueError("community adapter accepted an unsupported input")
    return dict(cases=reports, rejected=rejected)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(CommunityQ4(args.library, args.sha256)), indent=2))


if __name__ == "__main__":
    main()
