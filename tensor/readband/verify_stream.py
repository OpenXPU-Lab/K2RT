"""Check captured host results and the exact program bytes of both KL1 controls."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/kl1"))
from extract_image import image, require


def assess(folder):
    host = json.loads((folder / "host.json").read_bytes())
    extent, tile, moves = 64 * 1024 * 1024, 8192, 8192
    require(host["executed_on"] == "host mock" and host["physical_timing_ns"] is None and
            (host["extent_bytes"], host["tile_bytes"], host["guards_checked"], host["payload_cases_per_operation"],
             host["rejected_binding_inputs"], host["bad_topologies"]) == (extent, tile, 4, 2, 9, [0, 15]), "host proof coverage")
    expected_write = {"GM2LM_requests": 0, "LM2GM_requests": moves, "write_bytes": extent}
    expected_copy = {"GM2LM_requests": moves, "LM2GM_requests": moves, "read_bytes": extent, "write_bytes": extent,
                     "effective_payload_bytes": extent}
    require(host["write"] == expected_write and host["copy"] == expected_copy, "host byte ledger")
    result = {"device_execution": False, "logical_copy_payload_bytes": extent, "physical_hbm_measurement": None,
              "images": {}}
    for operation in ("write", "copy"):
        prefix = folder / f"stream-{operation}"
        entry = f"k2rt_readband_stream_{operation}"
        code = prefix.with_suffix(".bin").read_bytes()
        require(image(prefix.with_suffix(".elf").read_bytes()) == code, "ELF/program bytes must match")
        assembly = prefix.with_suffix(".asm").read_text(encoding="ascii")
        require(f"00000004 {entry}:" in assembly, "entry point")
        disassembled = bytearray()
        instructions = []
        for offset, data, name in re.findall(r"^\s*([\da-f]+):\s+((?:[\da-f]{2} ){3}[\da-f]{2})\s+(\w+)", assembly, re.M):
            require(int(offset, 16) == len(disassembled), "disassembly does not cover contiguous code")
            disassembled.extend(bytes.fromhex(data))
            instructions.append(name)
        require(disassembled == code, "disassembly must identify every byte of the image")
        reads = int(operation == "copy")
        require(instructions.count("l_gm2lm") == reads and instructions.count("s_lm2gm") == 1 and
                instructions.count("mfence") == 1 + reads, "unexpected GM traffic instruction")
        for i, name in enumerate(instructions):
            if name in ("l_gm2lm", "s_lm2gm"):
                require(instructions[i + 1] == "mfence", "missing completion fence")
        ir = prefix.with_suffix(".ll").read_text(encoding="ascii")
        signature = ("i32 addrspace(1)* %0, i32 %1" if operation == "write" else
                     "i32 addrspace(1)* %0, i32 addrspace(1)* %1")
        require(f"@{entry}({signature})" in ir, "unexpected argument ABI")
        require(len(re.findall(r'call void asm sideeffect "s_lm2gm[^\n]+\(i32 8192,', ir)) == 1 and
                len(re.findall(r"call void @llvm.xpu.gm2lm[^\n]+i32 8192\)", ir)) == reads,
                "unexpected GM request extent")
        result["images"][operation] = {"entry": entry, "bytes": len(code), "sha256": hashlib.sha256(code).hexdigest(),
                                       "static_GM2LM_sites": reads, "static_LM2GM_sites": 1,
                                       "completed_instruction_bytes_checked": len(disassembled)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.folder), indent=2))
