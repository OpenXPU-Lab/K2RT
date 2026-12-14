# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of image identity and the v04 entry representation."""

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import unittest

from compiler.lowbit.binding import Binding, Entry, check_bindings, check_bound, check_payload
from compiler.v04.commands import BUFFER, U32, U64


RAW = b"synthetic M4 machine code"
UPLOAD = RAW + bytes((0, 0, 0))
RAW_SHA = sha256(RAW).hexdigest()
M4_UPLOAD_SHA = sha256(UPLOAD).hexdigest()
M8_UPLOAD_SHA = sha256(b"synthetic M8 upload").hexdigest()
M4 = Binding(0, Entry("iq3_projection", "cl", 0, 4, 16, (BUFFER, BUFFER, U32)), M4_UPLOAD_SHA)
M8 = replace(M4, upload_sha256=M8_UPLOAD_SHA)


class BindingTests(unittest.TestCase):
    def test_m4_and_m8_need_distinct_symbols_on_one_owner(self):
        with self.assertRaisesRegex(ValueError, "conflicting image binding"):
            check_bindings((M4, M8))
        with self.assertRaisesRegex(ValueError, "conflicting image binding"):
            check_bindings((M8,), resident=(M4,))
        renamed = replace(M8, entry=replace(M8.entry, symbol="iq3_projection_m8"))
        self.assertIsNone(check_bindings((renamed,), resident=(M4,)))

    def test_idempotent_and_owner_local_registration(self):
        self.assertIsNone(check_bindings((M4, replace(M4)), resident=(M4, M4)))
        self.assertIsNone(check_bindings((replace(M8, owner=1),), resident=(M4,)))
        with self.assertRaisesRegex(ValueError, "conflicting image binding"):
            check_bindings((), resident=(M4, M8))

    def test_pc_engine_and_ordered_abi_participate_in_identity(self):
        for change in (dict(engine="sdnn"), dict(pc=4), dict(clusters=3), dict(cores=8),
                       dict(kinds=(BUFFER, U32, BUFFER)), dict(kinds=(BUFFER, BUFFER, U64))):
            with self.subTest(change=change):
                candidate = replace(M4, entry=replace(M4.entry, **change))
                with self.assertRaisesRegex(ValueError, "conflicting image binding"):
                    check_bindings((candidate,), resident=(M4,))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    check_bound(M4, candidate)

    def test_bound_identity_also_checks_owner_symbol_and_payload(self):
        self.assertIsNone(check_bound(M4, replace(M4)))
        renamed = replace(M4, entry=replace(M4.entry, symbol="other"))
        for candidate in (renamed, replace(M4, owner=1), M8, None):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, "does not match"):
                check_bound(M4, candidate)

    def test_entry_bounds_and_field_types(self):
        self.assertEqual(replace(M4.entry, pc=(1 << 32) - 4, kinds=(U64,) * 16).pc, (1 << 32) - 4)
        self.assertEqual(replace(M4.entry, clusters=1, cores=1, kinds=()).kinds, ())
        for change in (dict(symbol=""), dict(symbol="name\0alias"), dict(engine="cuda"),
                       dict(pc=True), dict(pc=-4), dict(pc=2), dict(pc=1 << 32),
                       dict(clusters=0), dict(clusters=5), dict(cores=True), dict(cores=17),
                       dict(kinds=(U64,) * 17), dict(kinds=(True,)), dict(kinds=(0,)), dict(kinds=[U32])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(M4.entry, **change)

    def test_binding_type_and_payload_pin_validation(self):
        for change in (dict(owner=False), dict(owner=-1), dict(owner=1 << 32),
                       dict(entry="iq3_projection"), dict(upload_sha256=M4_UPLOAD_SHA.upper()),
                       dict(upload_sha256=M4_UPLOAD_SHA[:-1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(M4, **change)
        for required, resident in (([M4], ()), ((M4,), []), ((M4.entry,), ()), ((), (None,))):
            with self.subTest(required=required, resident=resident), self.assertRaises(ValueError):
                check_bindings(required, resident=resident)
        with self.assertRaises(FrozenInstanceError):
            M4.owner = 1

    def test_payload_checks_independent_raw_and_upload_digests(self):
        self.assertIsNone(check_payload(M4, image_sha256=RAW_SHA, raw=RAW, upload=UPLOAD))
        unpadded = replace(M4, upload_sha256=RAW_SHA)
        self.assertIsNone(check_payload(unpadded, image_sha256=RAW_SHA, raw=RAW, upload=RAW))

    def test_payload_rejects_mismatches_and_interchanged_pins(self):
        with self.assertRaisesRegex(ValueError, "raw image SHA-256"):
            check_payload(M4, image_sha256=RAW_SHA, raw=UPLOAD, upload=RAW)
        with self.assertRaisesRegex(ValueError, "raw image SHA-256"):
            check_payload(M4, image_sha256=M4_UPLOAD_SHA, raw=RAW, upload=UPLOAD)
        with self.assertRaisesRegex(ValueError, "upload SHA-256"):
            check_payload(replace(M4, upload_sha256=RAW_SHA),
                          image_sha256=RAW_SHA, raw=RAW, upload=UPLOAD)
        with self.assertRaisesRegex(ValueError, "upload SHA-256"):
            check_payload(M4, image_sha256=RAW_SHA, raw=RAW, upload=UPLOAD + b"extra")

    def test_payload_requires_nonempty_bytes(self):
        for raw, upload in ((b"", UPLOAD), (RAW, b""), (memoryview(RAW), UPLOAD), (RAW, bytearray(UPLOAD))):
            with self.subTest(raw=raw, upload=upload), self.assertRaisesRegex(ValueError, "nonempty bytes"):
                check_payload(M4, image_sha256=RAW_SHA, raw=raw, upload=upload)


if __name__ == "__main__":
    unittest.main()
