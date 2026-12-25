"""Offline integrity and instruction-decode checks for the vec7 KL1 images."""

import re


HELD_ARMS = {
    "fix": "PD0 CL0 UND_INSTRUCTION, token 2202778",
    "cluster": "shared-memory and barrier qualification suspended",
}
HELD_IMAGES = {
    "3fc09d09b4e78c97ac1c6c7d53fda2e35c7391d76b59acbedb0dcb36ed69c979": "fix",
    "9407dd5406544610460185075ffa1550baa85163274b68d205671930cf262619": "cluster",
}
DECODED = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}[ \t]+){4})(\S+)", re.I)


def require_arms(arms):
    blocked = [f"{arm}: {HELD_ARMS[arm]}" for arm in arms if arm in HELD_ARMS]
    if blocked:
        raise ValueError("device route suspended (" + "; ".join(blocked) + ")")


def require_image(hexdigest):
    arm = HELD_IMAGES.get(hexdigest)
    if arm:
        require_arms((arm,))


def instruction_records(payload, disassembly):
    """Read all XPU words from the disassembler and verify each against KERNEL."""
    signatures = []
    in_kernel = False
    sections = 0
    for line in disassembly.splitlines():
        if line.startswith("Disassembly of section "):
            in_kernel = line == "Disassembly of section KERNEL:"
            sections += int(in_kernel)
        if not in_kernel:
            continue
        decoded = DECODED.match(line)
        if decoded:
            address = int(decoded[1], 16)
            raw = bytes.fromhex(decoded[2])
            signatures.append((address, raw, decoded[3]))
    if sections != 1 or len(payload) % 4 or not payload or len(signatures) * 4 != len(payload):
        raise ValueError("incomplete KERNEL disassembly")
    for index, (address, raw, _) in enumerate(signatures):
        expected = index * 4
        if address != expected or raw != payload[expected:expected + 4]:
            raise ValueError(f"KERNEL bytes or address differ at byte 0x{expected:x}")
    return signatures


def require_decoded(payload, disassembly):
    signatures = instruction_records(payload, disassembly)
    undecoded = [(address, raw, mnemonic) for address, raw, mnemonic in signatures
                 if not re.fullmatch(r"[a-z][a-z0-9_.]*", mnemonic) or mnemonic in ("invalid", "unknown")]
    if undecoded:
        summary = ", ".join(f"0x{address:x}=0x{int.from_bytes(raw, 'little'):08x} {name}"
                            for address, raw, name in undecoded[:4])
        raise ValueError("undecoded XPU KERNEL instruction " + summary)
