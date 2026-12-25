# SPDX-License-Identifier: Apache-2.0
"""Host-only regression fixtures for the ordered-flow image proof."""

from dataclasses import replace
from pathlib import Path
from struct import pack, pack_into
from tempfile import TemporaryDirectory
import unittest

from .proof import (BUILDS, DEFAULT_BASES, digest, load_build, normalize_listing,
                    pointer_spans, program, require_mac_words, timeline, verify, walk)


SHAPE = (1, 128, 1, 18, 1)


def synthetic_elf(image):
    header = bytearray(52)
    header[:7] = b"\x7fELF\x01\x01\x01"
    pack_into("<HHI", header, 16, 2, 254, 1)
    pack_into("<I", header, 32, 52)
    pack_into("<HHHHHH", header, 40, 52, 0, 0, 40, 3, 1)
    strings = b"\0.shstrtab\0KERNEL\0"
    start = (172 + len(strings) + 3) & ~3
    sections = bytes(40) + pack("<10I", 1, 3, 0, 0, 172, len(strings), 0, 0, 1, 0)
    sections += pack("<10I", 11, 1, 6, 0, start, len(image), 0, 0, 4, 0)
    return (bytes(header) + sections + strings).ljust(start, b"\0") + image


def source_bundle(folder, *, word=bytes(4), shown=None):
    elf = synthetic_elf(word)
    ir = b"; synthetic host unit test\n"
    shown = word if shown is None else shown
    listing = (f"\n/out/{folder.name}/block.elf:\tfile format ELF32-xpu\n\n"
               f"Disassembly of section KERNEL:\n    0: {shown.hex(' ')}\taddi zero, zero, 0\n").encode()
    for suffix, data in (("elf", elf), ("bin", word), ("asm", listing), ("ll", ir)):
        (folder / f"block.{suffix}").write_bytes(data)
    return replace(BUILDS["f16"], elf_sha256=digest(elf), image_sha256=digest(word),
                   ir_sha256=digest(ir), listing_sha256=digest(normalize_listing(listing)))


class ImageProofTest(unittest.TestCase):
    def test_pair_agreement_and_individual_hashes(self):
        with TemporaryDirectory() as temp:
            a = Path(temp) / "a"
            b = Path(temp) / "b"
            a.mkdir()
            b.mkdir()
            pin = source_bundle(a)
            self.assertEqual(source_bundle(b), pin)
            a_files, a_proof, raw_a = load_build(a, pin)
            b_files, b_proof, raw_b = load_build(b, pin)
            self.assertEqual(a_files, b_files)
            self.assertEqual(a_proof, b_proof)
            self.assertEqual(a_proof.decoded_words, 1)
            self.assertNotEqual(raw_a, raw_b)
            for ext in ("bin", "elf", "ll", "asm"):
                path = b / f"block.{ext}"
                data = path.read_bytes()
                path.write_bytes(data + b"changed")
                with self.subTest(extension=ext), self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                    load_build(b, pin)
                path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "distinct build"):
                verify(a, a, "f16", [SHAPE])

    def test_linked_words_and_architecture_guards(self):
        with TemporaryDirectory() as temp:
            a = Path(temp) / "a"
            a.mkdir()
            tests = ((bytes(4), b"\x01\0\0\0", "mismatching KL1 instruction"),
                     (bytes.fromhex("ab22030a"), None, "KL1 forbidden word"),
                     ((0x16 << 26).to_bytes(4, "little"), None, "unproved shared-memory transfer"))
            for word, shown, error in tests:
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    load_build(a, source_bundle(a, word=word, shown=shown))

    def test_mac_opcode_selector_and_disguised_accumulation(self):
        decoded = {4 * index: dict(op="mm", operands=f"zero, zero, zero, {mode}",
                                   bytes=(0xe0000003 | (mode << 6)).to_bytes(4, "little").hex())
                   for index, mode in enumerate((16, 18, 19))}
        require_mac_words(decoded)
        for row, message in (
                (dict(decoded[0], op="addi"), "opcode disagrees"),
                (dict(decoded[0], operands="zero, zero, zero, 18"), "selector disagrees"),
                (dict(op="mm_acc", operands="zero, zero, zero, 16",
                      bytes=(0xe0000004 | (16 << 6)).to_bytes(4, "little").hex()), "configuration or accumulation")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                require_mac_words({**decoded, 0: row})
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            program({0: dict(op="unknown", operands="")})

    def test_scalar_replay_waits_and_engine_ownership(self):
        code = {
            0: ("addi", ("sp", "zero", "16256")),
            4: ("lock", ("zero", "3")),
            8: ("dsmul", ("zero", "zero", "zero", "1")),
            12: ("xfence", ()),
            16: ("dsmadd", ("zero", "zero", "zero", "1")),
            20: ("xfence", ()),
            24: ("unlock", ("zero", "3")),
            28: ("ret", ()),
        }
        self.assertEqual(walk(code, 96, SHAPE, DEFAULT_BASES, 0, 5),
                         [(3, "dsmul", (0, 0, 0, 1)), (3, "dsmadd", (0, 0, 0, 1))])
        for pc, changed, message in (
                (12, ("andi", ("zero", "r27", "0")), "dependent EW"),
                (4, ("lock", ("zero", "2")), "outside its engine lock"),
                (12, ("sync", ()), "held across the cluster barrier"),
                (20, ("andi", ("zero", "r27", "0")), "unlock before fence")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                walk({**code, pc: changed}, 96, SHAPE, DEFAULT_BASES, 0, 5)

    def test_scale_dma_uses_the_selected_physical_format(self):
        shape = (1, 256, 64, 18, 1)
        f16 = [event for event in timeline(shape, "f16", DEFAULT_BASES, 2, 1) if event[0] == 6]
        f32 = [event for event in timeline(shape, "f32", DEFAULT_BASES, 2, 1) if event[0] == 6]
        scale = DEFAULT_BASES[2] & 0xffffffff
        self.assertEqual(f16, [(6, "l2_mov_cfg", (768, 19, 0, 0)),
                               (6, "l2_mov", (0, scale + 8192, 4096, 0)),
                               (6, "l2_mov_cfg", (768, 19, 0, 0)),
                               (6, "l2_mov", (8192, scale + 24576, 4096, 0))])
        self.assertEqual(f32, [(6, "l2_mov_cfg", (768, 3, 0, 0)),
                               (6, "l2_mov", (0, scale + 16384, 8192, 0)),
                               (6, "l2_mov_cfg", (768, 3, 0, 0)),
                               (6, "l2_mov", (8192, scale + 49152, 8192, 0))])

    def test_compact_input_keeps_the_last_full_ds_window_inside_the_dma(self):
        shape = (5, 512, 9, 19, 1)
        events = list(timeline(shape, "f16", DEFAULT_BASES, 0, 0, activation_layout="compact"))
        extent = pointer_spans(shape, "f16", DEFAULT_BASES, activation_layout="compact")[0]
        self.assertEqual(extent, 1536)
        self.assertEqual(events[1], (5, "l2_mov", (0, DEFAULT_BASES[0] & 0xffffffff, extent, 0)))
        shuffles = [event for event in events if len(event) == 3 and event[1] == "shuffle_batch"]
        self.assertEqual(shuffles[2:4], [(0, "shuffle_batch", (16, 128, 512, 1)),
                                        (0, "shuffle_batch", (16, 384, 513, 1))])
        self.assertEqual(shuffles[-2:], [(0, "shuffle_batch", (16, 1024, 4096, 1)),
                                        (0, "shuffle_batch", (16, 1280, 4097, 1))])
        self.assertEqual(shuffles[-1][2][1] + 16 * 16, extent)
        with self.assertRaisesRegex(ValueError, "requires FP16 scales"):
            pointer_spans(shape, "f32", DEFAULT_BASES, activation_layout="compact")

    def test_compact_extent_changes_aperture_with_small_m_only(self):
        _, w, s, y = DEFAULT_BASES
        pointers = (0x1ffffc000, w, s, y)
        shape = (1, 2048, 64, 18, 1)
        self.assertEqual(pointer_spans(shape, "f16", pointers, activation_layout="compact")[0], 9088)
        with self.assertRaisesRegex(ValueError, "cross-aperture"):
            pointer_spans(shape, "f16", pointers)
        for boundary in ((1, 128, 1, 18, 1), (32, 128, 2, 16, 1)):
            compact = pointer_spans(boundary, "f16", DEFAULT_BASES, activation_layout="compact")
            self.assertEqual(compact, pointer_spans(boundary, "f16", DEFAULT_BASES))

    def test_rejects_order_geometry_and_unsafe_addresses(self):
        for shape in ((1, 129, 1, 18, 1), (2, 128, 64, 19, 1), (1, 128, 33, 16, 1),
                      (1, 128, 1, 17, 1), (1, 128, 1, 18, 2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                pointer_spans(shape, "f16", DEFAULT_BASES)
        a, w, s, y = DEFAULT_BASES
        for bases in ((a + 1, w, s, y), (a, a, s, y), (a, w, 0x4ffffff00, y),
                      (a, w, 0x1000000000, y), (a, w, s, 0)):
            with self.subTest(bases=bases), self.assertRaises(ValueError):
                pointer_spans(SHAPE, "f32", bases)
        self.assertEqual(pointer_spans(SHAPE, "f32", DEFAULT_BASES), (1024, 2048, 512, 512))


if __name__ == "__main__":
    unittest.main()
