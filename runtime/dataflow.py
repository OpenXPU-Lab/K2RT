# SPDX-License-Identifier: Apache-2.0
"""Owner-bound heterogeneous replay and an explicit host-edge transfer control."""
from hashlib import sha256
import os
from math import frexp, isfinite
from pathlib import Path
from struct import unpack_from
from threading import get_ident

from compiler.registry import verify_streams
from compiler.v04.commands import Launch, Wait
from compiler.v04.dataflow import DYNAMIC, DYNAMIC_FAST, DYNAMIC_MAX, FAST, FIXED, RESTORE, compile_chain, encode_inputs
from compiler.v04.packed_graph import GUARD, join_streams
from tensor.kl1_bridge11.contract import reference
from .arena9 import stage
from .native import GraphCycle, Native
from .packed import PINS

BRIDGES = {DYNAMIC_MAX: "dynamic_max", DYNAMIC_FAST: "dynamic_fast", FIXED: "fixed", FAST: "fast", DYNAMIC: "dynamic", RESTORE: "rowscale"}
IMAGES = dict(dynamic_max="db7e76e7d9eed720f4d9fd04faf35cb9acb141564a3522ebe22822112cfae967",
              dynamic_fast="2dcb0f8247f01cbf65a9f569190cc6cb5fc339050c63e7cab664c838d88a240d",
              fast="2aa66fce9d8b4e1b654ace2cb8d4a3cc8c4fb77d5846c0e4f990cd0fa7ec629d",
              shared="de560527ef574966c8580e89856abb9b053a7ce5338da027e2e9a900d5df9b61",
              dynamic="1bd1e3b97abf0fb9fdfac3e80e13376f59ecb81cf3cf177279a8cdf14532b219",
              rowscale="d14106ab5b64de275145d9d925342b4d345e6928473a19bcb4fa7e3d82933665",
              compact=PINS["compact"], fixed="ff785543b8986606be67c6cdf0e859e90e49a3b23bb1eb39c2f3c331c43add18")


def image_for(kernel):
    return BRIDGES.get(kernel, "shared" if kernel.symbol == "k2rt_shared11" else "compact")


def check_record(status, shape):
    if len(status) != shape.spans[2]:
        raise ArithmeticError("missing or truncated status")
    if shape.shift is not None:
        if any(status):
            raise ArithmeticError("nonfinite intermediate or corrupt fixed status")
    else:
        for i in range(shape.m):
            row = status[64 * i:64 * (i + 1)]
            factor, = unpack_from("<f", row)
            if not (isfinite(factor) and frexp(factor)[0] == .5) or any(row[4:]):
                raise ArithmeticError("invalid dynamic row")


def host_encode(raw, shape):
    rows = [unpack_from(f"<{shape.k}I", raw, i * shape.stride * 4) for i in range(shape.m)]
    packed, status = reference(shape, rows)
    check_record(status, shape)
    return packed


class ChainSession:
    """One card lease, immutable weights, changing logical inputs, terminal synchronization."""

    def __init__(self, path, digest, grants, images, layers, rows, *,
                 strategy="auto", memory="auto", execution="resident", peers=(), reuse=True, catalog=None):
        self.path, self.digest = Path(path), digest
        self.layers, self.rows = tuple(layers), rows
        grants = tuple(map(dict, grants))
        if (len({g["ordinal"] for g in grants}) != len(grants) or len({g["pci"] for g in grants}) != 1
                or memory not in ("auto", "hbm", "shadow") or execution not in ("host", "resident", "fenced")):
            raise ValueError("invalid card or policy")
        self.host = execution == "host"
        self.encoder = host_encode
        self.memory, self.execution = memory, execution
        self.peers = tuple(peers)
        self.streams = compile_chain(self.layers, rows, [g["pd"] for g in grants],
                                     strategy=strategy, host_edges=self.host, images=images,
                                     peers=self.peers, reuse=reuse, catalog=catalog)
        owners = {s.owner for s in self.streams}
        self.grants = [g for g in grants if g["pd"] in owners]
        self.images = {k: bytes(v) for k, v in images.items()}
        self.mixed = any(s.records for s in self.streams)
        self._catalog = catalog
        self._verify_catalog()
        self.placement, self.translate = {}, {}
        self.native, self.state = None, "new"

    def _verify_catalog(self):
        for k in {image_for(c.kernel) for s in self.streams for c in s.commands[:-1]}:
            if k not in self.images or sha256(self.images[k]).hexdigest() != IMAGES[k]:
                raise ValueError("missing or mismatched image " + k)
        verify_streams(self.streams, self._catalog, lambda k: IMAGES[image_for(k)],
                       native=self.digest, grants=self.grants, kind="chain",
                       memory=self.memory, mode=self.execution)

    def __enter__(self):
        if self.state != "new" or sha256(self.path.read_bytes()).hexdigest() != self.digest:
            raise ValueError("session state or provider identity")
        if self._catalog is not None:
            self._verify_catalog()
        if (os.getenv("K2RT_V04_RESIDENT_IMAGES") != "1" or os.getenv("K2RT_V04_ENABLE_SDNN") != "1"
                or self.mixed != (os.getenv("K2RT_V04_MIXED_ENGINES") == "1")):
            raise RuntimeError("incorrect provider mode")
        self.thread = get_ident()
        self.state = "failed"
        self.native = n = Native(self.path, replay=True, sdnn=True, **({"mixed": True} if self.mixed else {}))
        try:
            n.open(self.grants)
            streams, inputs, outputs, records = [], [], [], []
            for s in self.streams:
                cmds, tr, info = stage(n, s.commands, s.regions, control=self.memory == "hbm",
                                       shadow=self.memory == "shadow")
                self.placement[s.owner], self.translate[s.owner] = info, tr
                for c in cmds[:-1]:
                    family, engine = image_for(c.kernel), "cl" if c.kernel in BRIDGES else "sdnn"
                    n.bind(s.owner, c.kernel, {"sha256": IMAGES[family], "pc": 0}, self.images[family], engine=engine)
                streams.append(cmds)
                inputs.extend(tr(v) for v, *_ in s.inputs)
                outputs.extend(tr(v) for v, *_ in s.outputs)
                records.extend(tr(v) for v in s.records)
            self.commands = join_streams(streams)
            self.cycles = []
            if self.host:
                for c in (cmd for group in streams for cmd in group[:-1]):
                    unit = (c, Wait(c.owner))
                    n.prevalidate(unit)
                    self.cycles.append(GraphCycle(n, unit, (c.arguments[0],), (c.arguments[3],)))
            else:
                if self.execution == "fenced":
                    self.commands = tuple(item for c in self.commands if isinstance(c, Launch)
                                          for item in (c, Wait(c.owner)))
                n.prevalidate(self.commands)
                self.cycle = GraphCycle(n, self.commands, inputs, outputs + records)
        except BaseException:
            self.close()
            raise
        self.state = "ready"
        return self

    def pack(self, codes):
        return encode_inputs(self.streams, self.layers[0].weights, codes)

    def _begin(self):
        if self.state not in ("ready", "complete") or self.thread != get_ident():
            raise RuntimeError("unsafe session state or foreign owner")
        self.state = "failed"

    def _host_request(self, data):
        cycles, inputs, results = iter(self.cycles), iter(data), []
        for stream in self.streams:
            edges = iter(stream.edges)
            for _ in stream.inputs:
                payload = next(inputs)
                for i in range(len(self.layers)):
                    raw, = next(cycles)((payload,))
                    if i + 1 < len(self.layers):
                        payload = self.encoder(raw, next(edges)[2])
                results.append(raw)
        return results

    def request(self, codes):
        return self.request_packed(self.pack(codes))

    def request_packed(self, data):
        self._begin()
        routes = [route for s in self.streams for route in s.outputs]
        if self.host:
            if type(data) is not tuple or len(data) != len(routes):
                raise ValueError("input count")
            raw = self._host_request(data)
        else:
            raw = self.cycle(data)
            edges = (edge for s in self.streams for edge in s.edges)
            for record, (_, _, shape) in zip(raw[len(routes):], edges, strict=True):
                check_record(record, shape)
            raw = raw[:len(routes)]
        results = [bytearray(w.n * self.rows * 4) for w in (self.layers[-1].weights, *self.peers)]
        for j, ((_, start, m, stride, n), payload) in enumerate(zip(routes, raw, strict=True)):
            out = results[j % len(results)]
            if n == stride:
                contiguous = payload
            else:
                contiguous = b"".join(payload[i * stride * 4:(i * stride + n) * 4] for i in range(m))
            out[start * n * 4:(start + m) * n * 4] = contiguous
        self.last, self.state = data, "complete"
        return tuple(map(bytes, results)) if self.peers else bytes(out)

    def verify_storage(self):
        """Read guards, inputs, weights, and every encoded edge outside the timed path."""
        if self.state != "complete":
            raise RuntimeError("no completed request")
        self._begin()
        incoming = iter(self.last)
        for stream in self.streams:
            tr = self.translate[stream.owner]
            blobs = {}
            for view, expected, mutable in stream.regions:
                raw = self.native.download(tr(view))
                end = len(GUARD) + stream.mutable.get(view.allocation, 0)
                if (not mutable and raw != expected) or raw[:len(GUARD)] != GUARD or raw[end:] != expected[end:]:
                    raise RuntimeError("guard, tail or immutable storage changed")
                blobs[view.allocation] = raw[len(GUARD):end]
            for v, *_ in stream.inputs:
                if blobs[v.allocation] != next(incoming):
                    raise RuntimeError("input changed")
            for i, (y, a, shape) in enumerate(stream.edges):
                rows = [unpack_from(f"<{shape.k}I", blobs[y.allocation], r * shape.stride * 4)
                        for r in range(shape.m)]
                packed, status = reference(shape, rows)
                if not self.host and status != blobs[stream.records[i].allocation]:
                    raise RuntimeError("status or dynamic row factor mismatch")
                if blobs[a.allocation] != packed:
                    raise RuntimeError("encoded edge mismatch")
        self.state = "complete"

    def close(self):
        if self.native and self.native.session:
            if get_ident() != self.thread:
                raise RuntimeError("only the lease owner may close")
            self.state = "failed"
            if self.native.close() or self.native.session:
                raise RuntimeError("unresolved session, retain lease and inspect device")
        self.state = "closed"

    def __exit__(self, *exc):
        self.close()
