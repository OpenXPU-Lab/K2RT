"""Static admission for linked KL1 images using a trusted KL1 objdump listing."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from struct import Struct


ELF_HEADER = Struct("<16sHHIIIIIHHHHHH")
SECTION = Struct("<10I")
INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}[ \t]+){4})(\S+)(.*)", re.I)
KNOWN_CROSS_ARCH = {bytes.fromhex("ab22030a"): "XPU2 fix2float_u.rz r5, r6"}
RETIRED_CL_IMAGES = {
    "09d142a649832e8be2766b127dd7e3e4d23b3398754d3a6952c86d8807ff5e18": (18740, "KL1 SSE oversize fault"),
    "8df397aec10df4ec09f920ba596dfe6e17f7113fb7a38d318d980d2385585245": (2284, "2026-11-23 typed SM fault"),
    "bdbc6e36d88be15d01de00152e3ed8bce65708a6cd0448285d0f28cb6d75b581": (1532, "hw8isaq typed SM fault"),
}
# The six most significant bits distinguish the five KL1 SM transfer opcodes.
SM_OPCODE = {0x16: "l_sm2lm", 0x17: "s_lm2sm", 0x1a: "l_gm2sm", 0x1b: "s_sm2gm", 0x1c: "bl_sm2lm"}
SM_MNEMONICS = frozenset(SM_OPCODE.values())
CL_SSE_CODE_LIMIT = 16 * 1024


@dataclass(frozen=True)
class Admission:
    elf_sha256: str
    image_sha256: str
    image_bytes: int
    decoded_words: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_kl1_words(image):
    """Reject confirmed cross-generation words before reading any mnemonic."""
    require(image and len(image) % 4 == 0, "KL1 KERNEL word extent")
    for offset in range(0, len(image), 4):
        raw = image[offset:offset + 4]
        name = KNOWN_CROSS_ARCH.get(raw)
        if name is not None:
            raise ValueError(f"KL1 forbidden word at {offset:#x}: {raw.hex()} ({name})")


def require_nonretired_image(image):
    """Reject an exact faulted raw image, including when followed by padding."""
    for digest, (extent, reason) in RETIRED_CL_IMAGES.items():
        if sha256(image[:extent]).hexdigest() == digest:
            raise ValueError(f"cannot stage retired image {digest}: {reason}")


def decode(image, assembly, *, section=None):
    """Verify one trusted instruction listing has exactly the supplied machine words."""
    require_kl1_words(image)
    source = assembly.read_text(encoding="utf-8") if isinstance(assembly, Path) else assembly
    result = {}
    active = section is None
    found = False
    for line in source.splitlines():
        if line.startswith("Disassembly of section ") and section is not None:
            active = line == f"Disassembly of section {section}:"
            if active:
                require(not found, f"duplicate {section} listing")
                found = True
            continue
        if not active:
            continue
        row = INSTRUCTION.match(line)
        if not row:
            continue
        pc = int(row[1], 16)
        raw = bytes.fromhex(row[2])
        op = row[3]
        require(pc == 4 * len(result) and image[pc:pc + 4] == raw and
                re.fullmatch(r"[a-z][a-z0-9_.]*", op) is not None and not op.startswith("fix2float_u."),
                f"invalid or mismatching KL1 instruction at {pc:#x}")
        result[pc] = dict(pc=hex(pc), bytes=raw.hex(), op=op, operands=row[4].strip())
    require(section is None or found, f"missing {section} listing")
    require(len(image) == len(result) * 4, "incomplete device decode")
    return result


def _sections(blob):
    require(len(blob) >= ELF_HEADER.size and blob[:7] == b"\x7fELF\x01\x01\x01", "little-endian ELF32 required")
    _, kind, machine, version, entry, ph_off, sh_off, _, eh_size, ph_size, ph_count, sh_size, sh_count, name_idx = \
        ELF_HEADER.unpack_from(blob)
    require((kind, machine, version, entry, eh_size) == (2, 0xfe, 1, 0, ELF_HEADER.size), "KL1 executable at PC0 required")
    require(not ph_count or (ph_size == 32 and ph_off >= eh_size and ph_off + ph_size * ph_count <= len(blob)),
            "invalid ELF program table")
    require(sh_off >= eh_size and sh_size == SECTION.size and 0 < name_idx < sh_count and
            sh_off + sh_count * sh_size <= len(blob), "invalid ELF section table")
    rows = [SECTION.unpack_from(blob, sh_off + i * sh_size) for i in range(sh_count)]
    require(rows[name_idx][1] == 3, "invalid ELF section names table")
    for row in rows:
        _, kind, _, _, start, size, *_ = row
        require(kind == 8 or start + size <= len(blob), "ELF section exceeds file")
    start, size = rows[name_idx][4:6]
    names = blob[start:start + size]
    result = []
    for row in rows:
        begin = row[0]
        end = names.find(b"\0", begin)
        require(0 <= begin <= end < len(names), "invalid ELF section name")
        result.append((names[begin:end], row))
    return result


def _kernel(blob, sections):
    text = [row for name, row in sections if name == b"KERNEL"]
    require(len(text) == 1, "ELF must contain exactly one KERNEL section")
    _, kind, flags, vaddr, start, size, *_ = text[0]
    require((kind, flags, vaddr) == (1, 6, 0) and size and size % 4 == 0 and start % 4 == 0,
            "invalid executable KERNEL extent")
    return blob[start:start + size]


def admit_linked(elf, assembly, *, image=None, engine=None):
    """Validate a linked ELF and, when supplied, the exact unpadded runtime image.

    Pass a listing from the platform's pinned KL1 decoder. Each listed word is
    bound to the linked ELF. Raw SM transfer classes and the known XPU2 word
    are checked independently of those labels. This policy has no SM proof
    provider. Pass ``engine="cl"`` for a KL1 CL submission to check its padded
    SSE code size. The caller qualifies hardware behavior and numerical results.
    """
    if image is not None:
        require_nonretired_image(image)
    sections = _sections(elf)
    linked = _kernel(elf, sections)
    if engine == "cl":
        submitted = (len(linked) + 63) & ~63
        require(submitted <= CL_SSE_CODE_LIMIT, "KL1 CL SSE code exceeds 16 KiB after 64-byte alignment")
    require_nonretired_image(linked)
    require(image is None or image == linked, "runtime image differs from linked ELF KERNEL")
    require(not any(row[1] in (4, 9) and row[5] for _, row in sections), "unresolved ELF relocations")
    require_kl1_words(linked)
    for offset in range(0, len(linked), 4):
        word = int.from_bytes(linked[offset:offset + 4], "little")
        if (name := SM_OPCODE.get(word >> 26)) is not None:
            raise ValueError(f"unproved shared-memory transfer at {offset:#x}: {name}")
    require(not any(name in (b"SHARED_MEMORY", b".sh.bss", b".sh.data") and row[5] for name, row in sections),
            "unproved shared-memory section")
    listing = decode(linked, assembly, section="KERNEL")
    require(not any(row["op"] in SM_MNEMONICS for row in listing.values()), "shared-memory mnemonic and raw word disagree")
    return Admission(sha256(elf).hexdigest(), sha256(linked).hexdigest(), len(linked), len(listing))


def admit_files(elf, assembly, *, image=None, engine=None):
    """Path entry point for a build/window guard."""
    runtime_image = None if image is None else Path(image).read_bytes()
    return admit_linked(Path(elf).read_bytes(), Path(assembly), image=runtime_image, engine=engine)
