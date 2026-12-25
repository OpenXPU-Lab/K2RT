# SPDX-License-Identifier: Apache-2.0
"""Card-wide native packed projections. Callers supply live exclusive grants."""
from hashlib import sha256
import os
from struct import pack
from pathlib import Path
from threading import get_ident

from compiler.registry import verify_streams
from compiler.v04.packed_graph import GUARD, compile_card, join_streams
from compiler.v04.packed_math import projection_tiles
from tensor.kl1_flow9.contract import IMAGE_SHA256
from .arena9 import stage
from .native import GraphCycle, Native


PINS = {"compact": "6198f352385922764f54504f459a25755d110142642f0078732e75676d7e672d",
        "panel": "61a8ddf674cf1fcfafd4f73a5670df5f5cc81fce83ce2c7b8c020226cc34930e",
        "f16": IMAGE_SHA256,
        "f32": "6479d9524ad49e7e918aba1330424198f489920eb8a5e77c0b7800889476b1d4"}


class PackedSession:
    """Prepare once. run() is one graph dispatch with one wait per active domain.

    One owning thread, one exclusive card lease. The caller retains the lease
    until close succeeds. An uncertain return poisons this session permanently.
    Input scales must remain constant across activation updates.
    """
    def __init__(self, native_path, native_hash, grants, image, activations, weights, *,
                 strategy="auto", fuse=True, panel=False, memory="auto", repeats=1, objective="resident",
                 reduction="ordered", catalog=None):
        self.weights = tuple(weights)
        if not self.weights:
            raise ValueError("empty graph")
        self.a = activations
        self.image = bytes(image)
        kind = "compact" if activations.layout == "compact" else self.weights[0].scale_dtype
        self.pin = PINS["panel" if panel else kind]
        if reduction == "shared":
            from compiler.v04.reduce11 import SHARED_IMAGE_SHA256
            self.pin = SHARED_IMAGE_SHA256
        if sha256(self.image).hexdigest() != self.pin:
            raise ValueError("incorrect image for ordered projection ABI")
        self.path = Path(native_path).resolve(strict=True)
        self.digest = native_hash
        grants = tuple(map(dict, grants))
        self.domains = compile_card(self.a, self.weights, [g["pd"] for g in grants],
                                    strategy=strategy, fuse=fuse, panel=panel, objective=objective,
                                    reduction=reduction, catalog=catalog)
        self.grants = [g for g in grants if g["pd"] in {d.owner for d in self.domains}]
        if len({g["ordinal"] for g in grants}) != len(grants) or len({g["pci"] for g in grants}) != 1:
            raise ValueError("expected distinct physical grants on one card")
        if memory not in ("auto", "hbm", "shadow") or type(repeats) is not int or not 1 <= repeats <= 64:
            raise ValueError("memory or repetition policy")
        self.memory, self.repeats = memory, repeats
        self.placement, self.translate = {}, {}
        self.state = "new"
        self.native = None
        self._geometry = self._contract(self.a)
        self._catalog = catalog
        self._verify_catalog()

    def _verify_catalog(self):
        verify_streams(self.domains, self._catalog, lambda _: self.pin, native=self.digest,
                       grants=self.grants, kind="packed", memory=self.memory, mode=self.repeats)

    @classmethod
    def from_codes(cls, native_path, native_hash, grants, images, codes, m, k, projections, *,
                   activation_scales=1.0, scale_dtype="auto", layout="auto", objective="request", **options):
        """One logical device, explicitly supplied set of admitted variants."""
        from compiler.v04.packed_graph import prepare_card
        if options.get("reduction") == "shared":
            if layout == "padded" or scale_dtype == "f32" or "reduce11-shared" not in images:
                raise ValueError("shared K32 requires its admitted image and compact FP16 layout")
            _, a, weights = prepare_card(codes, m, k, projections, activation_scales=activation_scales,
                                         scale_dtype="f16", layout="compact", available=("compact",))
            return cls(native_path, native_hash, grants, images["reduce11-shared"], a, weights,
                       objective=objective, **options)
        variant, a, weights = prepare_card(codes, m, k, projections, activation_scales=activation_scales,
                                           scale_dtype=scale_dtype, layout=layout, available=images.keys())
        return cls(native_path, native_hash, grants, images[variant], a, weights, objective=objective, **options)

    def pack(self, codes):
        """Pack replacement codes in the graph's fixed numerical and storage contract."""
        from compiler.v04.packed_math import _pack_rows
        return _pack_rows(codes, self.a.m, self.a.k, self.weights[0].mode,
                          self.a.activation_scales, self.a.layout)

    def __enter__(self):
        if self.state != "new" or sha256(self.path.read_bytes()).hexdigest() != self.digest:
            raise ValueError("session state or provider identity")
        if self._catalog is not None:
            if sha256(self.image).hexdigest() != self.pin:
                raise ValueError("changed packed image")
            self._verify_catalog()
        if any(os.getenv(k) != "1" for k in ("K2RT_V04_RESIDENT_IMAGES", "K2RT_V04_ENABLE_SDNN")):
            raise ValueError("resident SDNN must be enabled before starting this worker")
        self.thread = get_ident()
        self.native = native = Native(self.path, replay=True, sdnn=True)
        self.state = "failed"
        try:
            native.open(self.grants)
            streams = []
            for d in self.domains:
                commands, translate, info = stage(native, d.commands, d.regions,
                                                 control=self.memory == "hbm", shadow=self.memory == "shadow")
                self.placement[d.owner] = info
                self.translate[d.owner] = translate
                native.bind(d.owner, commands[0].kernel, {"sha256": self.pin, "pc": 0}, self.image, engine="sdnn")
                streams.append(commands)
            self.commands = join_streams(streams, self.repeats)
            native.prevalidate(self.commands)
            self._cycle = None
        except BaseException:
            self.close()
            raise
        self.state = "ready"
        return self

    def _begin(self, *, output=False):
        if self.state not in (("complete",) if output else ("ready", "complete")) or get_ident() != self.thread:
            raise RuntimeError("unsafe session state or foreign owner")
        self.state = "failed"

    def update(self, a):
        if self._contract(a) != self._geometry:
            raise ValueError("activation geometry changed")
        for w in self.weights:
            projection_tiles(a, w)
        if any((x.row_start, x.m) != (y.row_start, y.m) for x, y in zip(a.tiles, self.a.tiles, strict=True)):
            raise ValueError("tiling changed")
        self._begin()
        for d in self.domains:
            for v, tile in zip(d.activations, a.tiles, strict=True):
                self.native.upload(self.translate[d.owner](v), tile.x)
                whole, _, _ = d.regions[v.allocation]
                d.regions[v.allocation] = whole, GUARD + tile.x + GUARD, False
        self.a, self.state = a, "ready"

    def run(self):
        self._begin()
        self.native.execute(self.commands)
        self.state = "complete"

    @staticmethod
    def _contract(a):
        scales = a.activation_scales
        return (a.m, a.k, a.bits, a.layout, pack(f"<{len(scales)}f", *scales),
                tuple((t.row_start, t.m, len(t.x)) for t in a.tiles))

    def request(self, a):
        """Upload one changed activation, dispatch, wait and fetch all outputs.

        Same resident graph as update/run/outputs, with one provider ABI call.
        No Python synchronization between the endpoints of the graph.
        """
        if self._contract(a) != self._geometry:
            raise ValueError("activation contract changed")
        self._begin()
        if self._cycle is None:
            incoming = tuple(self.translate[d.owner](v) for d in self.domains for v in d.activations)
            outgoing = tuple(self.translate[d.owner](v) for d in self.domains for v, *_ in d.outputs)
            self._cycle = GraphCycle(self.native, self.commands, incoming, outgoing)
        result = self._cycle(tuple(t.x for _ in self.domains for t in a.tiles))
        self.a = a
        return self._assemble(iter(result))

    def outputs(self):
        self._begin(output=True)
        return self._assemble(self.native.download(self.translate[d.owner](v))
                              for d in self.domains for v, *_ in d.outputs)

    def _assemble(self, payloads):
        out = [bytearray(self.a.m * w.n * 4) for w in self.weights]
        for d in self.domains:
            for view, start, rows, n, routes in d.outputs:
                raw = next(payloads)
                if len(raw) != view.size:
                    raise RuntimeError("short device read")
                for index, src, dst, count in routes:
                    for r in range(rows):
                        off = ((start + r) * self.weights[index].n + dst) * 4
                        pos = (r * n + src) * 4
                        out[index][off:off + count * 4] = raw[pos:pos + count * 4]
        self.state = "complete"
        return tuple(map(bytes, out))

    def verify_storage(self):
        """Expensive readback for conformance runs, excluded from graph timing."""
        self._begin(output=True)
        for d in self.domains:
            for v, tile in zip(d.activations, self.a.tiles, strict=True):
                whole, _, _ = d.regions[v.allocation]
                d.regions[v.allocation] = whole, GUARD + tile.x + GUARD, False
            lengths = {y.allocation: y.size for y, *_ in d.outputs}
            for view, blob, output in d.regions:
                raw = self.native.download(self.translate[d.owner](view))
                if output:
                    end = len(GUARD) + lengths[view.allocation]
                    if raw[:len(GUARD)] != GUARD or raw[end:] != blob[end:]:
                        raise RuntimeError("output guard or physical tail changed")
                elif raw != blob:
                    raise RuntimeError("input or guard modified")
        self.state = "complete"

    def close(self):
        if self.native and self.native.session:
            if get_ident() != self.thread:
                raise RuntimeError("only the lease owner may close")
            self.state = "failed"
            if self.native.close() or self.native.session:
                raise RuntimeError("owner retained, keep lease and inspect device health")
        self.state = "closed"

    def __exit__(self, *exc):
        self.close()
