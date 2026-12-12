"""Checked MLIR import and KL1 local-memory SSA lowering for packed GEMV."""
from dataclasses import dataclass
from iree.compiler import ir

CONTRACT = dict(layout="row_group_le", scale="finite_nonnegative_f16",
                activation="signed_unit", dot="i32", reduction="ordered_f32_rne_mul_add")
FORMATS = {"ptq1_0": (28, 26), "i4_le_pad2": (68, 64)}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Projection:
    name: str
    rows: int
    k: int
    encoding: str
    block: int
    scale: int
    tile: int

    @property
    def slab_bytes(self):
        return 32 * (self.k // 128) * self.block

    @property
    def tile_dma(self):
        return (self.tile * self.block + 63) & -64

    def schedule(self):
        return dict(symbol=self.name, format=self.encoding, contract=CONTRACT,
                    k=self.k, rows=self.rows, bytes_per_block=self.block,
                    groups_per_tile=self.tile, tiles_per_row=self.k // (128*self.tile),
                    input_dma=self.tile*128, weight_dma=self.tile_dma,
                    grid=[4, 16], active_cores_per_cluster=8, rows_per_dispatch=32,
                    dispatches=self.rows//32,
                    argument_strides_bytes=[0, self.slab_bytes, 2048],
                    argument_sizes_bytes=[self.k, self.slab_bytes, 2048],
                    output_f32_stride_bytes=64, alignment=64,
                    launch_approved=False, device_verified=False)


def names(op):
    return set(op.attributes)


def tensor(value, rank, element):
    require(isinstance(value.type, ir.RankedTensorType), "ranked tensor required")
    t = ir.RankedTensorType(value.type)
    require(t.rank == rank and t.has_static_shape and t.encoding is None and
            str(t.element_type) == element, "tensor shape, precision or encoding")
    return list(t.shape)


def parse(text):
    with ir.Context() as ctx:
        # Only this custom operation may be unregistered. Everything else is
        # checked by the MLIR verifier and the closed structural checks below.
        ctx.allow_unregistered_dialects = True
        try:
            module = ir.Module.parse(text)
            module.operation.verify()
        except ir.MLIRError as exc:
            raise ValueError("invalid MLIR") from exc
        funcs = list(module.body.operations)
        require(not names(module.operation) and len(funcs) == 1, "one function")
        f = funcs[0].operation
        require(f.name == "func.func" and names(f) == {"sym_name", "function_type"}
                and len(f.regions[0].blocks) == 1, "public single-block function")
        body = f.regions[0].blocks[0]
        require(len(body.operations) == 2 and len(body.arguments) == 2, "GEMV and return")
        op, ret = [item.operation for item in body.operations]
        require(op.name == "k2rt.block_gemv" and not op.regions and not op.successors
                and list(op.operands) == list(body.arguments) and len(op.results) == 1
                and ret.name == "func.return" and not names(ret)
                and list(ret.operands) == list(op.results), "unsupported SSA graph")
        require(names(op) == set(CONTRACT) | {"format"} and
                all(isinstance(op.attributes[a], ir.StringAttr) for a in names(op)), "operation fields")
        attrs = {a: ir.StringAttr(op.attributes[a]).value for a in names(op)}
        encoding = attrs.pop("format")
        require(encoding in FORMATS and attrs == CONTRACT, "arithmetic or layout contract")
        block, scale = FORMATS[encoding]
        k, = tensor(body.arguments[0], 1, "si8")
        rows, groups, width = tensor(body.arguments[1], 3, "ui8")
        require(tensor(op.results[0], 1, "f32") == [rows] and width == block and
                k == 128*groups and groups > 0 and groups % 8 == 0 and
                rows > 0 and rows % 32 == 0, "incompatible or unaligned dimensions")
        require(max(k, rows*groups*block, rows*64) < 2**31, "address range")
        # At most 8 KiB of DMA staging. A multiple of eight blocks yields
        # aligned or half-line starts. The total number of tiles is even
        # across a slab, so rounding each weight read stays inside the slab.
        tile = max(g for g in range(8, 65, 8) if groups % g == 0 and
                   g*128 + ((g*block + 63) & -64) <= 8192)
        return Projection(ir.StringAttr(f.attributes["sym_name"]).value,
                          rows, k, encoding, block, scale, tile)


def validate_weights(p, weights):
    require(len(weights) == p.slab_bytes, "one slab required")
    for start in range(0, len(weights), p.block):
        i = start + p.scale
        require(weights[i+1] < 0x7c, "negative or nonfinite scale")
        if p.encoding == "i4_le_pad2":
            require(weights[i+2:i+4] == bytes(2), "INT4 padding")


class SSA:
    """Build word-addressed integer expressions in the current basic block."""
    def __init__(self):
        self.lines = []
        self.index = 0

    def put(self, expr):
        self.index += 1
        name = f"%t{self.index}"
        self.lines.append(f"  {name} = {expr}")
        return name

    def binary(self, op, a, b):
        return self.put(f"{op} i32 {a}, {b}")

    def load(self, base, index):
        ptr = self.put(f"getelementptr i32, i32* {base}, i32 {index}")
        return self.put(f"load i32, i32* {ptr}, align 4")

    def field(self, base, index, width, signed):
        shift = {4: 3, 8: 2}[width]
        word = self.load(base, self.binary("lshr", index, shift))
        lane = self.binary("and", index, 32//width - 1)
        pos = self.binary("mul", lane, width)
        value = self.binary("and", self.binary("lshr", word, pos), (1 << width)-1)
        if signed:
            sign = 1 << (width-1)
            return self.binary("sub", self.binary("xor", value, sign), sign)
        return value

    def dot(self, previous, first, span, digits, x_base, trits):
        label = f"decode{first}"
        self.lines.extend([f"  br label %{label}", label+":",
            f"  %j{first} = phi i32 [0, %{previous}], [%jn{first}, %{label}]",
            f"  %a{first} = phi i32 [0, %{previous}], [%an{first}, %{label}]"])
        j, acc = f"%j{first}", f"%a{first}"
        code = self.field("%block", self.binary("add", j, first), 8 if trits else 4, not trits)
        for digit in range(digits):
            if trits:
                triple = self.binary("mul", code, 3)
                q = self.binary("sub", self.binary("lshr", triple, 8), 1)
                code = self.binary("and", triple, 255)
            else:
                q = code
            x = self.field("%act", self.binary("add", j, x_base+digit*span), 8, True)
            acc = self.binary("add", acc, self.binary("mul", x, q))
        self.lines.extend([f"  %an{first} = add i32 {acc}, 0",
            f"  %jn{first} = add i32 {j}, 1",
            f"  %end{first} = icmp eq i32 %jn{first}, {span}",
            f"  br i1 %end{first}, label %done{first}, label %{label}", f"done{first}:"])
        return f"done{first}", acc


def arithmetic(p):
    s = SSA()
    # Every group is reduced exactly in i32 (max absolute sum 131072).
    # The initial state comes from the preceding tile, never a tile subtotal.
    s.lines.extend(["define void @project(i32* %x, i32* %w, i32* %state) alwaysinline nounwind {",
        "entry:", "  %initial = load i32, i32* %state, align 4",
        "  %prior = bitcast i32 %initial to float", "  br label %group", "group:",
        "  %g = phi i32 [0, %entry], [%next, %reduce]",
        "  %sum = phi float [%prior, %entry], [%updated, %reduce]",
        f"  %wb = mul i32 %g, {p.block//4}", "  %xb = mul i32 %g, 32",
        "  %block = getelementptr i32, i32* %w, i32 %wb",
        "  %act = getelementptr i32, i32* %x, i32 %xb"])
    trits = p.encoding == "ptq1_0"
    segments = [(0,16,5), (16,8,5), (24,2,4)] if trits else [(0,128,1)]
    previous, offset, dot = "group", 0, 0
    for first, span, digits in segments:
        previous, partial = s.dot(previous, first, span, digits, offset, trits)
        dot = s.binary("add", dot, partial)
        offset += span*digits
    require(offset == 128, "decoder coverage")
    word = s.load("%block", p.scale//4)
    h = s.binary("lshr", word, 16) if p.scale % 4 else s.binary("and", word, 65535)
    s.lines.extend([f"  %tiny = icmp ult i32 {h}, 1024",
        "  br i1 %tiny, label %subnormal, label %normal", "subnormal:",
        f"  %mant = sitofp i32 {h} to float", "  %small = fmul float %mant, 0x3E70000000000000",
        "  br label %reduce", "normal:", f"  %rebias = add i32 {h}, 114688",
        "  %bits = shl i32 %rebias, 13", "  %large = bitcast i32 %bits to float",
        "  br label %reduce", "reduce:",
        "  %scale = phi float [%small, %subnormal], [%large, %normal]",
        f"  %intdot = sitofp i32 {dot} to float", "  %product = fmul float %intdot, %scale",
        "  %updated = fadd float %sum, %product", "  %next = add i32 %g, 1",
        f"  %last = icmp eq i32 %next, {p.tile}",
        "  br i1 %last, label %exit, label %group", "exit:",
        "  %final = bitcast float %updated to i32", "  store i32 %final, i32* %state, align 4",
        "  ret void", "}"])
    return "\n".join(s.lines)+"\n"
