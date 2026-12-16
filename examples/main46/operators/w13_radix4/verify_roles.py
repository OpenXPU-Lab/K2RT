# SPDX-License-Identifier: Apache-2.0
"""Offline-only admission of the four exact image identities. No binding or launch."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

PIN = '03fa91fca70a1dc0a98a04697f1138e00e7b579476fc0449f066d4dc3a2daaf9'


def roles():
    data = Path(__file__).with_name("roles.json").read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("radix role manifest drift")
    return json.loads(data)


def identify(role, payload, elf):
    spec = roles()[role]
    end = spec["image_bytes"]
    if (type(payload) is not bytes or type(elf) is not bytes or
            len(payload) != spec["loader_bytes"] or len(payload) % 64 or any(payload[end:]) or
            sha256(payload[:end]).hexdigest() != spec["image_sha256"] or
            sha256(payload).hexdigest() != spec["loader_sha256"] or
            sha256(elf).hexdigest() != spec["elf_sha256"]):
        raise ValueError("incorrect loader, padding or ELF")
    return spec


def main(checkout, build):
    if not __debug__:
        raise RuntimeError("assertions required")
    sys.path.insert(0, str(checkout / "tensor/kl1_isa8"))
    from admission import admit_files
    records = {}
    for role, spec in roles().items():
        pair = []
        for side in ("a", "b"):
            base = build / side / role
            stem = base.with_suffix
            raw = stem(".bin").read_bytes()
            assert len(raw) == spec["image_bytes"]
            payload = raw.ljust((len(raw)+63)&~63, b"\0")
            elf = stem(".elf").read_bytes()
            identify(role, payload, elf)
            proof = asdict(admit_files(stem(".elf"), stem(".asm"), image=stem(".bin"), engine=spec["engine"]))
            assert all(spec[k] == v for k, v in proof.items())
            symbol = spec["entry"]
            assert stem(".asm").read_text().count(f"00000004 {symbol}:") == 1
            args, = re.findall(rf"^define .*?xpu_kernel void @{symbol}\((.*)\) local_unnamed_addr", stem(".ll").read_text(), re.M)
            assert args.count("addrspace(1)*") == len(spec["arguments"]) == 1+args.count(",")
            pair.append(proof)
        assert pair[0] == pair[1]
        records[role] = spec
    print(json.dumps(records, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
