# SPDX-License-Identifier: Apache-2.0
"""A synchronous PyTorch inference module backed by the resident tensor ABI."""

import ctypes as C
import threading
import time

import torch

from lower import CODES, require, shape
from resident import API, H, Info, Node, P, REPLICATE, ROWS, Stats, U, unpack
from run_routes import Options


def tensor_api(lib):
    dll = C.CDLL(str((lib/"libk2rt_tensor.so").resolve()))
    api, written = API(), U()
    request = (U*5)(1, 0, 0, 0, C.sizeof(API))
    require(dll.k2rt_tensor_get_api(request, C.byref(api), C.byref(written)) == 0
            and (api.major, api.minor, api.reserved, api.bytes) == (1, 0, 0, C.sizeof(API))
            and written.value == 112, "resident ABI 1.0")
    api._library = dll
    return api


class ResidentExport(torch.nn.Module):
    """Bind a checked static export and keep its weights resident across calls."""

    def __init__(self, api, ir, plan, params, key, route):
        super().__init__()
        require(route in ("pd0", "pd1", "rows"), "unknown placement")
        allocation = key["budget"][route]
        require(allocation["fits"] and max(allocation["granted_bytes"]) <= key["arena"],
                "per-domain physical budget")
        self.api, self.context, self.handles = api, P(), []
        self.thread = threading.get_ident()
        self.failed = False
        self.input_shape = tuple(ir["dims"][len(params)])
        self.output_shape = tuple(ir["dims"][ir["result"]])
        self.last_call = None
        self.eval()
        policy = {"pd0": 1, "pd1": 2, "rows": ROWS}[route]
        opts = Options((H*2)(key["arena"], key["arena"]), policy, 0)
        try:
            self._ok(api.open(0, C.byref(opts), C.byref(self.context)), "open")
            for slot, extent in enumerate(plan["shapes"]):
                rows, cols = (1, *extent) if len(extent) == 1 else extent
                handle = H()
                if slot <= len(params):
                    placement = REPLICATE if slot < len(params) and route == "rows" else policy
                    self._ok(api.alloc(self.context, rows, cols, placement, C.byref(handle)), "allocate")
                else:
                    self._ok(api.like(self.context, self.handles[len(params)], cols, C.byref(handle)), "allocate like")
                self.handles.append(handle)
                if slot < len(params):
                    src = params[slot]
                    self._ok(api.upload(self.context, handle, src.data_ptr(), src.nbytes), "upload weight")
                info = Info()
                self._ok(api.info(self.context, handle, C.byref(info)), "placement info")
                expected_rows = allocation["rows"]
                if slot < len(params):
                    expected_rows = {"pd0": [rows, 0], "pd1": [0, rows], "rows": [rows, rows]}[route]
                require((info.rows, info.cols, info.refs) == (rows, cols, 1)
                        and list(info.local_rows) == expected_rows, "allocated view disagrees with placement")
            def token(value):
                return 0 if value is None else self.handles[plan["slots"][value]].value
            self.nodes = (Node*len(ir["nodes"]))(*(Node(CODES[node["op"]], 0, token(node["x"]), token(node["w"]),
                                                       token(node["y"]), 0, 0) for node in ir["nodes"]))
            self.input, self.output = token(len(params)), token(ir["result"])
        except BaseException:
            self.close()
            raise

    def _ok(self, status, detail):
        if status:
            self.failed = True
            raise RuntimeError(f"resident export {detail} failed ({status})")

    def _owner(self):
        require(self.thread == threading.get_ident(), "resident export owner thread")

    def stats(self):
        self._owner()
        state = Stats()
        self._ok(self.api.stats(self.context, C.byref(state)), "stats")
        return unpack(state)

    @torch.no_grad()
    def forward(self, x):
        self._owner()
        require(self.context and not self.failed and not self.training and shape(x) == self.input_shape
                and not x.requires_grad, "resident export input or state")
        y = torch.empty(self.output_shape, dtype=torch.float32, device="cpu")
        clock = time.monotonic_ns
        begin = clock()
        self._ok(self.api.upload(self.context, self.input, x.data_ptr(), x.nbytes), "upload input")
        graph_begin = clock()
        self._ok(self.api.graph(self.context, self.nodes, len(self.nodes)), "submit graph")
        graph_end = clock()
        self._ok(self.api.download(self.context, self.output, y.data_ptr(), y.nbytes), "download output")
        self.last_call = dict(begin=begin, graph_begin=graph_begin, graph_end=graph_end, end=clock())
        return y

    def close(self):
        self._owner()
        if not self.context:
            return None
        retired = None
        try:
            if not self.failed:
                for handle in reversed(self.handles):
                    self._ok(self.api.release(self.context, C.byref(handle)), "release")
                    require(not handle.value, "unreleased handle")
                retired = self.stats()
        finally:
            status = self.api.close(C.byref(self.context))
            require(not self.context and status == 0, f"resident export close failed ({status})")
        return retired
