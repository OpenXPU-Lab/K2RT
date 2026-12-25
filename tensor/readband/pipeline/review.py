"""Check numerical host receipts, byte identity and fences for the three target images."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/kl1"))
from extract_image import image, require


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def local_reg(instruction):
    return instruction[3].split(", ")[1]


def check_split(records, issues, fence, output_issue):
    issue = issues[2]
    registers = [local_reg(records[i]) for i in issues[:3]]
    require(len(set(registers)) == 3, "X and weight destinations share a local register")
    for register, offset in zip(registers, (-4096, -6144, -8192)):
        require(any((r[2], r[3]) == ("addi", f"{register}, r30, {offset}") for r in records[:issue]),
                "unexpected stack address for a split slot")
    body = records[issue + 1:fence]
    require({r[2] for r in body} <= {"addi", "andi", "lw_lm", "add", "slli", "sub", "mul", "srli", "bne"},
            "unexpected opcode in the split window")
    require(sum(r[2] == "mul" for r in body) == 4, "dot-product lanes outside the split window")
    loads = []
    for before, load in zip(body, body[1:]):
        if load[2] == "lw_lm":
            require(before[2] == "add" and load[3].endswith(f"0({before[3].split(', ')[0]})"),
                    "cannot trace local load to its base")
            loads.append(before[3].split(", ")[1])
    require(sorted(loads) == sorted(registers[:2]), "split window reads outside the resident sources")
    require(any(r[2] == "add" and local_reg(r) == registers[2]
                for r in records[fence + 1:output_issue]), "second weight lane unused after fence")
    region = {r[0] for r in records[issue + 1:fence + 1]}
    for pc, _, op, operands in records:
        if op.startswith("b"):
            branch = re.search(r"(-?\d+) <", operands)
            require(branch is not None, "unresolved branch target")
            target = pc + int(branch[1])
            require((pc in region) == (target in region), "branch enters or bypasses the split fence")
    return {"address_registers": registers, "pre_fence_loads_from": loads, "pre_fence_static_mul": 4}


def inspect(folder, variant):
    slots = 1 if variant == "s1" else 2
    split = variant == "split"
    entry = f"k2rt_hbm_gemv_{variant}"
    prefix = folder / f"gemv-{variant}"
    data = {suffix: prefix.with_suffix(f".{suffix}").read_bytes()
            for suffix in ("asm", "bin", "elf", "ll", "sections")}
    pins = json.loads(Path(__file__).with_name("images.lock.json").read_bytes())
    for suffix, blob in data.items():
        require(sha(blob) == pins["artifacts"].get(f"gemv-{variant}.{suffix}"), "independent build digest")
    for filename, expected in pins["source"].items():
        require(sha(Path(__file__).with_name(filename).read_bytes()) == expected, "candidate source digest")
    code = data["bin"]
    asm = data["asm"].decode("ascii")
    ir = data["ll"].decode("ascii")
    require(0 < len(code) <= 16384 and image(data["elf"]) == code, "ELF KERNEL bytes")
    require(f"00000004 {entry}:" in asm, "kernel entry")
    signature = re.search(rf"(?m)^define .* xpu_kernel void @{entry}\(([^\n]*)\)", ir)
    require(signature is not None, "missing global ABIs")
    args = signature[1].split(", ")
    require(len(args) == 3 and all(a.startswith("i32 addrspace(1)* ") for a in args),
            "expected W, X and Y as three global word pointers")

    reads = list(re.finditer(
        r"call void @llvm\.xpu\.gm2lm\(i8\* nonnull (%\d+), [^\n]*, i32 0, i32 (\d+)\)", ir
    ))
    writes = re.findall(r'call void asm sideeffect "s_lm2gm[^\n]*\(i32 (\d+),', ir)
    require([match[2] for match in reads] == ["4096", "2048", "2048"] and writes == ["64"],
            "DMA byte requests")
    require(len({match[1] for match in reads}) == slots + 1, "distinct local DMA slots")
    allocations = re.findall(r"(%\d+) = alloca \[512 x i32\], align 64", ir)
    require(len(allocations) == slots, "weight tile slots")
    require(len(re.findall(r"alloca \[1024 x i32\], align 64", ir)) == 1, "vector tile")
    require(len(re.findall(r"alloca \[16 x i32\], align 64", ir)) == 1, "output tile")

    records = [(int(offset, 16), bytes.fromhex(word), op, operand.strip())
               for offset, word, op, operand in re.findall(
                   r"^\s*([\da-f]+):\s+((?:[\da-f]{2} ){3}[\da-f]{2})\s+(\w+)([^\r\n]*)",
                   asm, re.M)]
    require([r[0] for r in records] == list(range(0, len(code), 4))
            and b"".join(r[1] for r in records) == code, "complete disassembly byte identity")
    counts = Counter(r[2] for r in records)
    require(counts["l_gm2lm"] == 3 and counts["s_lm2gm"] == 1 and counts["mfence"] == 4,
            "concrete DMA and fence count")
    require(not any(k.startswith(("dma", "l2_", "xfence", "call", "k_unpack")) for k in counts),
            "unrecognized DMA, call or unpack path")
    transfer_windows = []
    issues = [i for i, item in enumerate(records) if item[2] in ("l_gm2lm", "s_lm2gm")]
    fences = [i for i, item in enumerate(records) if item[2] == "mfence"]
    for ordinal, (issue, fence) in enumerate(zip(issues, fences)):
        address, _, op, operand = records[issue]
        body = records[issue + 1:fence]
        require(issue < fence and (ordinal + 1 == len(issues) or fence < issues[ordinal + 1]),
                "more than one GM transfer in flight")
        if split and ordinal == 2:
            require("cfg_haddr" in [r[2] for r in records[issue - 4:issue]], "split high-address setup")
        else:
            require({r[2] for r in body} <= {"addi", "andi", "slli", "add"},
                    "unexpected instruction before synchronous completion fence")
        transfer_windows.append({
            "pc": address, "op": op, "operands": operand,
            "completion_fence_distance_instructions": fence - issue,
        })
    stack = [item[3] for item in records if item[2] == "addi" and item[3].startswith("sp, sp, -")]
    require(len(stack) == 1, "unique stack frame")
    frame = int(stack[0].rsplit("-", 1)[1])
    require(4096 + 2048 * slots + 64 <= frame < 16256, "local frame extent")
    details = {
        "entry": entry, "weight_slots": slots, "split_issue": split, "global_pointer_arguments": 3,
        "local_frame_bytes": frame, "image_bytes": len(code),
        "padded_image_bytes": (len(code) + 63) & ~63,
        "sha256_by_artifact": {name: sha(blob) for name, blob in data.items()},
        "DMA_sites": transfer_windows, "machine_instruction_counts": dict(sorted(counts.items())),
    }
    if split:
        details["split_window"] = check_split(records, issues, fences[2], issues[3])
        first_consume = ir.index(f"i32]* {allocations[0]}, i32 0")
        second_consume = ir.index(f"i32]* {allocations[1]}, i32 0")
        ir_fence = ir.index("@llvm.xpu.mfence()", reads[2].end())
        require(reads[2].end() < first_consume < ir_fence < second_consume, "IR weight consumption order")
    return details


def assess(folder):
    contract = json.loads((folder / "xtdk-contract.json").read_bytes())
    require(contract["sha256"] == "2e8f33cb51e6fbc56d916412b91fbc3b70974ebe497396138932b380895bcd9a"
            and contract["split_helper_requires_explicit_high_address_and_fence"], "XtDK split contract")
    host = json.loads((folder / "host.json").read_bytes())
    require(host == {
        "backend": "CPU-MOCK", "seeds": [281941, 918109], "rows": 16384, "columns": 4096,
        "invalid_geometries_per_case": 4, "weight_requests": 32768, "weight_read_bytes": 67108864,
        "vector_requests": 16, "vector_read_bytes": 65536,
        "output_requests": 1024, "output_write_bytes": 65536,
        "guarded_ranges": 3, "split_weight_requests": 16384, "split_fences": 16384,
        "device_timing_ns": None,
    }, "host coverage or byte ledger")
    results = {}
    for seed in host["seeds"]:
        reference = (folder / f"case-{seed}-reference.bin").read_bytes()
        require(len(reference) == 65536, "INT32 oracle extent")
        for variant in ("s1", "s2", "split"):
            require((folder / f"case-{seed}-{variant}.bin").read_bytes() == reference,
                    "GEMV differs from independent scalar reference")
        results[seed] = sha(reference)
    variants = [inspect(folder, variant) for variant in ("s1", "s2", "split")]
    require(len({v["sha256_by_artifact"]["bin"] for v in variants}) == len(variants),
            "candidate images unexpectedly identical")
    return {
        "classification": "CPU mock and static target compilation",
        "device_execution": False, "confirmed_device_overlap": None,
        "physical_hbm_bytes": None, "physical_hbm_bandwidth": None,
        "xtdk_contract": contract, "logical_traffic_per_case": host,
        "result_sha256_by_seed": results, "variants": variants,
    }


if __name__ == "__main__":
    print(json.dumps(assess(Path(sys.argv[1])), indent=2))
