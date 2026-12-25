"""Check artifacts from two KL1 builds and the sanitizer-enabled host run."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/kl1"))
from extract_image import image, require


ARMS = {
    "quant0": ("quant0", 4096, 64, 3, 3),
    "quant4": ("quant4", 576, 64, 3, 3),
    "quant8": ("quant8", 1088, 64, 3, 3),
    "hbm-cyclic": ("hbm_cyclic", 8192, 64, 2, 1),
    "hbm-contig": ("hbm_contig", 8192, 64, 2, 1),
    "hbm-chain": ("hbm_chain", 8192, 64, 2, 1),
}
SUFFIXES = ("asm", "bin", "elf", "ll", "sections")
COMPILER_ARCHIVE = "ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a"
CONTAINER_ID = "sha256:7069e6530d30257add1d1ebf91f51e35935da96101729eaa550aeec7fa09bdea"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(folder, arm):
    entry, packet, write_packet, pointers, scalars = ARMS[arm]
    data = {suffix: (folder / f"{arm}.{suffix}").read_bytes() for suffix in SUFFIXES}
    kernel = data["bin"]
    asm = data["asm"].decode("ascii")
    ir = data["ll"].decode("ascii")
    require(f"00000004 k2rt_v02_{entry}:" in asm and image(data["elf"]) == kernel, f"{arm} entry and KERNEL")
    require(0 < len(kernel) <= 16384, f"{arm} code envelope")
    signature = re.search(rf"(?m)^define .* xpu_kernel void @k2rt_v02_{entry}\(([^\n]*)\)", ir)
    require(signature is not None, f"{arm} target ABI missing")
    args = signature[1].split(", ")
    require(len(args) == pointers + scalars and
            all("addrspace(1)* " in arg for arg in args[:pointers]) and
            all(arg.startswith("i32 ") for arg in args[pointers:]), f"{arm} target ABI")
    ir_reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*, i32 0, i32 (\d+)\)", ir)
    ir_writes = re.findall(r'call void asm sideeffect "s_lm2gm[^\n]*\(i32 (\d+),', ir)
    require(list(map(int, ir_reads)) == ([4096, packet] if pointers == 3 else [packet]) and
            list(map(int, ir_writes)) == [write_packet], f"{arm} target IR transfer sizes")
    local = [(int(n), kind) for n, kind in re.findall(r"alloca \[(\d+) x (float|i8)\], align 64", ir)]
    local_bytes = sum(size * (4 if kind == "float" else 1) for size, kind in local)
    require(local_bytes == packet + 64 + (4096 if pointers == 3 else 0), f"{arm} local array extent")
    require(not re.search(r"\b(?:fast|reassoc|contract)\b|@llvm\.f(?:ma|muladd)\b", ir), f"{arm} FP contraction")

    records = [(int(offset, 16), bytes.fromhex(word), op, operand.strip())
               for offset, word, op, operand in re.findall(
                   r"^\s*([\da-f]+):\s+((?:[\da-f]{2} ){3}[\da-f]{2})\s+(\w+)([^\r\n]*)",
                   asm, re.M)]
    require([r[0] for r in records] == list(range(0, len(kernel), 4)) and
            b"".join(r[1] for r in records) == kernel, f"{arm} disassembly bytes")
    counts = Counter(r[2] for r in records)
    require(counts["l_gm2lm"] == 2 and counts["s_lm2gm"] == 1 and
            counts["mfence"] == counts["cfg_haddr"] == 3, f"{arm} concrete DMA sites")
    require(not any(op.startswith(("dma", "l2_", "xfence", "call", "jal", "k_unpack", "madd", "fma"))
                    for op in counts), f"{arm} unexplained DMA, call or fused operation")
    require(counts["add_s"] > 0 and (counts["mul_s"] > 0) == (pointers == 3), f"{arm} FP operation sites")
    transfers = []
    for index, row in enumerate(records):
        if row[2] not in ("l_gm2lm", "s_lm2gm"):
            continue
        config = max(i for i in range(index) if records[i][2] == "cfg_haddr")
        require(index - config <= 8 and records[index + 1][2] == "mfence", f"{arm} unsynchronized DMA")
        require(not any(r[2].startswith(("b", "j", "ret")) for r in records[config + 1:index]),
                f"{arm} control transfer before DMA issue")
        transfers.append({"op": row[2], "configure_pc": records[config][0],
                          "issue_pc": row[0], "fence_pc": records[index + 1][0]})
    require(len({site["configure_pc"] for site in transfers}) == 3, f"{arm} reused setup across sites")
    stack = [int(r[3].rsplit("-", 1)[1]) for r in records if r[2] == "addi" and r[3].startswith("sp, sp, -")]
    require(len(stack) == 1 and local_bytes <= stack[0] < 16256, f"{arm} local frame")
    return {"entry": f"k2rt_v02_{entry}", "target_args": args, "payload_bytes": len(kernel),
            "padded_payload_bytes": (len(kernel) + 63) & ~63,
            "local_frame_bytes": stack[0], "local_arrays_bytes": local_bytes,
            "ir_read_sizes_B": list(map(int, ir_reads)), "ir_write_sizes_B": list(map(int, ir_writes)),
            "machine_DMA": transfers, "sha256": {key: sha(blob) for key, blob in data.items()}}


def check_receipts(root):
    fixture_dir, host_dir = root / "fixtures", root / "host-final"
    fixtures = json.loads((fixture_dir / "manifest.json").read_bytes())["cases"]
    observations = [json.loads(line) for line in (host_dir / "host.jsonl").read_bytes().splitlines()]
    require(len(fixtures) == 8 and len(observations) == 25, "case and observation coverage")
    receipts = {}
    for entry in observations:
        require(entry["guards"] and entry["invalid_calls_zero_packets"], "host buffer or malformed case")
        key = ((entry["case"], entry["bits"]) if entry["kind"] == "quant"
               else (entry["rows"], entry["variant"]))
        require(key not in receipts, "duplicate host observation")
        receipts[key] = entry
    for case in fixtures:
        i = case["index"]
        for item in case["files"].values():
            blob = (fixture_dir / item["path"]).read_bytes()
            require(len(blob) == item["bytes"] and sha(blob) == item["sha256"], "fixture file identity")
        oracle = case["files"]["oracle"]["sha256"]
        rows, batch = case["rows"], case["batch"]
        tiles, groups = case["cols_padded"] // 1024, case["rows_padded"] // 16
        for bits in (case["bits"], 0):
            entry = receipts[i, bits]
            weight_packet = {0: 4096, 4: 576, 8: 1088}[bits]
            parts = (("weight", batch * rows * tiles, weight_packet),
                     ("input", batch * groups * tiles, 4096), ("output", batch * groups, 64))
            for field, packets, payload in parts:
                require((entry[f"{field}_packets"], entry[f"{field}_bytes"]) == (packets, packets * payload),
                        f"{field} traffic mismatch")
            require(entry["words"] == case["rows_padded"] * batch and
                    sha((host_dir / f"{i:02d}-quant{bits}.bin").read_bytes()) == oracle, "quant bits")
    hbm = {}
    for rows in (4096, 16384, 32768):
        sums = set()
        for arm in ("cyclic", "contig", "chain"):
            entry = receipts[rows, arm]
            require((entry["words"], entry["weight_packets"], entry["input_packets"], entry["input_bytes"],
                     entry["output_packets"], entry["output_bytes"]) ==
                    (rows, 0, rows * 2, rows * 16384, rows // 16, rows * 4), "HBM traffic mismatch")
            sums.add(sha((host_dir / f"hbm-{rows}-{arm}.bin").read_bytes()))
        require(len(sums) == 1 and
                receipts[rows, "cyclic"]["address_trace_fnv64"] == receipts[rows, "chain"]["address_trace_fnv64"] and
                receipts[rows, "cyclic"]["address_trace_fnv64"] != receipts[rows, "contig"]["address_trace_fnv64"],
                "HBM equal output or controlled address mapping mismatch")
        hbm[rows] = sums.pop()
    return observations, hbm


def assess(root, historical):
    a, b = root / "build-final-a", root / "build-final-b"
    contract = (a / "xtdk-read-contract.json").read_bytes()
    require((b / "xtdk-read-contract.json").read_bytes() == contract, "XtDK header reproducibility")
    header = json.loads(contract)
    require(header["sha256"] == "2e8f33cb51e6fbc56d916412b91fbc3b70974ebe497396138932b380895bcd9a" and
            header["synchronous_helper_configures_high_address_and_fences"], "XtDK header identity")
    variants = {}
    for arm in ARMS:
        for suffix in SUFFIXES:
            filename = f"{arm}.{suffix}"
            require((a / filename).read_bytes() == (b / filename).read_bytes(), f"{filename} rebuild mismatch")
        variants[arm] = inspect(a, arm)
    require(len({arm["sha256"]["bin"] for arm in variants.values()}) == len(variants), "unique images")
    observations, hbm = check_receipts(root)
    reference = (root / "host-final" / "hbm-4096-cyclic.bin").read_bytes()
    prior = {}
    for path in historical:
        raw = path.read_bytes()
        require(raw == reference * 6, "historical 64 MiB XDNN row sums differ")
        prior[str(path)] = {"sha256": sha(raw), "verified_words": len(raw) // 4}
    return {
        "classification": "compiled KL1 candidate and CPU host mock",
        "compiler_package_sha256": COMPILER_ARCHIVE, "container_image_id": CONTAINER_ID,
        "independent_target_artifacts_identical": len(SUFFIXES) * len(ARMS),
        "xtdk_header": header, "variants": variants, "host_observations": observations,
        "hbm_single_output_sha256_by_rows": hbm, "historical_xdnn_row_sum": prior, "device_execution": False,
        "device_duration_ns": None, "physical_hbm_read_bytes": None, "physical_hbm_write_bytes": None,
        "physical_hbm_bandwidth": None, "physical_overlap": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("--historical-64m", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(assess(args.evidence_root, args.historical_64m), indent=2))
