"""Review fresh two-pointer KL1 row candidates using shared ELF verification."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "runtime/admission"))
from image_review import FILE_LINE, catalog, digest, extract_kernel, need, symbol

ENTRY = "k2rt_readband_row_sum"
CONFIGS = ((2,1024,0), (2,8192,0), (4,1024,0), (4,8192,0),
           (8,1024,0), (8,8192,0), (4,8192,1))
INST = re.compile(
    r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+){4})([a-z0-9_]+)([^\r\n]*)$",
    re.M,
)


def receipt(folder):
    raw = (folder / "build.log").read_bytes()
    text = raw.decode("ascii")
    need("/pkg: OK" in text, "unverified tool archive")
    rows = [(Path(p.decode("ascii")).name, h.decode("ascii")) for h, p in FILE_LINE.findall(raw)]
    need(len(dict(rows)) == len(rows), "duplicate artifact in build log")
    files = dict(rows)
    shared_tools = catalog()["toolchain"]["tools"]
    for tool in ("clang-10", "xpu-crt.xpu", "xpu-kernel.t", "lld"):
        need(files[tool] == shared_tools[tool], "unrecognized compiler artifact " + tool)
    for name in ("row_sum.xpu", "row_kernel.sh"):
        need(files[name] == digest((HERE / name).read_bytes()), "source or recipe changed")
    builds = set(re.findall(r"(?m)^BUILD ([^\r\n]+)\r?$", text))
    return files, builds, digest(raw)


def check_ir(raw, tile):
    ir = raw.decode("ascii")
    signature = re.search(r"(?m)^define [^\n]* xpu_kernel void @" + ENTRY + r"\(([^\n]*)\)", ir)
    need(signature is not None, "missing target kernel signature")
    pointers = signature[1].split(", ")
    need(len(pointers) == 2 and all(p.startswith("float addrspace(1)* ") for p in pointers),
         "two global FP32 pointer ABI")
    reads = re.findall(r"(?m)^\s*call void @llvm\.xpu\.gm2lm\([^\n]*, i32 0, i32 (\d+)\)", ir)
    writes = re.findall(r"(?m)^\s*call void asm sideeffect \"s_lm2gm[^\n]*\(i32 (\d+),", ir)
    need(reads == [str(tile)] and writes == ["64"], "unexpected transfer width or lowering")
    return {"pointers":2, "argument_words":4, "load_width":tile, "store_width":64}


def detail(folder, files, builds, cores, tile, sample):
    name = f"c{cores}-t{tile}" + ("-sample" if sample else "")
    config = f"{name} READBAND_CORES={cores} READBAND_TILE_BYTES={tile} READBAND_SAMPLE_CONTROL={sample}"
    need(config in builds, "missing build configuration")
    data = {suffix: (folder / f"{name}.{suffix}").read_bytes()
            for suffix in ("ll", "elf", "asm", "sections", "bin")}
    for s, blob in data.items():
        need(files[f"{name}.{s}"] == digest(blob), "artifact differs from build receipt")
    kernel = extract_kernel(data["elf"])
    start, pc, _, thunk = symbol(data["elf"], "_start", 2, wide=False)
    section, entry, _, fn = symbol(data["elf"], ENTRY, 2, wide=False)
    need(start == section == "KERNEL" and pc == 0 and entry == len(thunk) == 4
         and thunk == bytes.fromhex("040000f0") and kernel == data["bin"] == thunk+fn
         and fn[-4:] == bytes.fromhex("010000fc"), "linked entry, KERNEL payload or ret")
    abi = check_ir(data["ll"], tile)
    instructions = [(int(at, 16), bytes.fromhex(encoded), op, operand.strip())
                    for at, encoded, op, operand in INST.findall(data["asm"].decode("ascii"))]
    need([at for at, _, _, _ in instructions] == list(range(0, len(kernel), 4))
         and b"".join(b for _, b, _, _ in instructions) == kernel, "disassembly byte identity")
    ops = Counter(op for _, _, op, _ in instructions)
    reads = 1 if tile == 1024 else 2  # XtDK duplicates the fixed two-tile row loop.
    need(ops["l_gm2lm"] == reads and ops["s_lm2gm"] == ops["ret"] == 1
         and ops["mfence"] == ops["cfg_haddr"] == reads+1
         and not any(op.startswith(("l2_", "dma", "xfence", "call")) for op in ops),
         "unexpected concrete GM/LM or device instruction path")
    transfer = {"l_gm2lm", "s_lm2gm"}
    register_only = {"addi", "andi"}
    for i, (_, _, op, _) in enumerate(instructions):
        if op in transfer:
            window = [r[2] for r in instructions[i+1:i+5]]
            need("mfence" in window and set(window[:window.index("mfence")]) <= register_only,
                 "transfer not fenced before further memory access or branch")
    stack = [operand for _, _, op, operand in instructions if op == "addi" and operand.startswith("sp,")]
    need(len(stack) == 4 and stack[0] == "sp, zero, 16256", "unexpected stack setup")
    frame = re.fullmatch(r"sp, sp, -(\d+)", stack[1])
    need(frame is not None, "bad stack adjustment")
    frame = int(frame[1])
    need(tile+64 <= frame < 16256 and stack[2:] == [f"sp, r30, -{frame}", f"sp, sp, {frame}"],
         "local frame or stack restore")
    need(0 < len(kernel) <= 16384, "image length")
    transfer = kernel + bytes(-len(kernel) % 64)
    return dict(variant=name, launch={"clusters":4, "cores":16, "active_per_cluster":cores},
                workload={"rows":4096, "cols":4096, "sample_control":bool(sample)},
                entry=ENTRY, pc=0, function_offset=entry, abi=abi,
                bytes=len(kernel), sha256=digest(kernel), transfer_bytes=len(transfer),
                transfer_sha256=digest(transfer), stack_frame_bytes=frame, local_stack=[16256-frame,16256],
                instructions=dict(sorted(ops.items())))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compare", type=Path, help="independent output directory for byte-for-byte comparison")
    a = p.parse_args()
    files, builds, build_hash = receipt(a.images)
    variants = [detail(a.images, files, builds, *v) for v in CONFIGS]
    need(len({v["sha256"] for v in variants}) == len(variants), "aliased candidate images")
    record = {"evidence":"host_static", "build_log_sha256":build_hash,
              "device_execution_authorized":False, "variants":variants}
    if a.compare is not None:
        need(a.images.resolve() != a.compare.resolve(), "expected independent output directories")
        other_files, other_builds, other_hash = receipt(a.compare)
        second = [detail(a.compare, other_files, other_builds, *v) for v in CONFIGS]
        need(files == other_files and builds == other_builds and variants == second,
             "rebuild artifacts or paths differ")
        record["rebuild"] = {"byte_identical_image_artifacts":5*len(second),
                             "build_log_sha256":other_hash, "identical_log":other_hash == build_hash}
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
