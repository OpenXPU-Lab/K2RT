# SPDX-License-Identifier: Apache-2.0
"""Host-only boundaries for KL1 CL code admission."""

from pathlib import Path
from struct import pack_into
from tempfile import TemporaryDirectory
import unittest

from tensor.kl1_flow9.test_proof import synthetic_elf
from .admission import admit_files, admit_linked


def artifact(size):
    raw = bytes(size)
    asm = "Disassembly of section KERNEL:\n" + "".join(
        f"{pc:x}: 00 00 00 00\taddi zero, zero, 0\n" for pc in range(0, size, 4))
    return synthetic_elf(raw), asm, raw


class ClSizeAdmission(unittest.TestCase):
    def test_cl_includes_16_kib_and_accounts_for_alignment(self):
        for size in (16380, 16384):
            with self.subTest(size=size):
                elf, asm, raw = artifact(size)
                accepted = admit_linked(elf, asm, image=raw, engine="cl")
                self.assertEqual(accepted.image_bytes, size)
                self.assertEqual(accepted.decoded_words, size // 4)

    def test_oversize_rejects_both_cl_entry_points_only(self):
        elf, asm, raw = artifact(16388)
        with self.assertRaisesRegex(ValueError, "KL1 CL SSE code exceeds 16 KiB"):
            admit_linked(elf, asm, engine="cl")
        for engine in (None, "sdnn"):
            with self.subTest(engine=engine):
                self.assertEqual(admit_linked(elf, asm, image=raw, engine=engine).image_bytes, len(raw))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "code.elf").write_bytes(elf)
            (folder / "code.asm").write_text(asm, encoding="ascii")
            (folder / "code.bin").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "KL1 CL SSE code exceeds 16 KiB"):
                admit_files(folder / "code.elf", folder / "code.asm", image=folder / "code.bin", engine="cl")

    def test_foreign_elf_fails_identity_before_cl_size(self):
        elf, asm, _ = artifact(16388)
        foreign = bytearray(elf)
        pack_into("<H", foreign, 18, 3)
        with self.assertRaisesRegex(ValueError, "KL1 executable at PC0 required"):
            admit_linked(foreign, asm, engine="cl")


if __name__ == "__main__":
    unittest.main()
