# SPDX-License-Identifier: Apache-2.0
from dataclasses import FrozenInstanceError, replace
from threading import Thread
from unittest import TestCase

from runtime.endpoints36 import Access, Allocation, EndpointLease, Space, overlaps


class EndpointTests(TestCase):
    def setUp(self):
        self.lease = EndpointLease()
        self.host = Allocation(Space.HOST, None, None, "input", "host-session", 1, 5, 32)
        self.hbm = Allocation(Space.HBM, 0, 0, "device", 1, 7, 5, 32)
        self.l3 = Allocation(Space.L3, 1, 2, "device", 1, 7, 5, 32)
        self.memory = {allocation.key: bytearray(allocation.capacity)
                       for allocation in (self.host, self.hbm, self.l3)}
        self.live = {allocation.key: allocation for allocation in (self.host, self.hbm, self.l3)}
        for allocation in self.live.values():
            self.lease.register(allocation, attest=self.attest, release=self.release, readback=self.readback)

    def attest(self, allocation):
        return self.live.get(allocation.key) == allocation

    def readback(self, endpoint):
        return bytes(self.memory[endpoint.allocation.key][endpoint.offset:endpoint.stop])

    def write(self, endpoint, raw):
        self.memory[endpoint.allocation.key][endpoint.offset:endpoint.stop] = raw

    def release(self, allocation):
        del self.live[allocation.key]
        return True

    def endpoint(self, allocation, offset=0, *, initialized=False, access=Access.READ_WRITE):
        return self.lease.endpoint(allocation, offset=offset, extent=8, dtype="f32",
                                   shape=(1, 2), layout="contiguous", access=access, initialized=initialized)

    def copy(self, use):
        self.write(use.writes[0], self.readback(use.reads[0]))
        return "copy receipt"

    def test_host_hbm_and_remote_l3_require_explicit_commit(self):
        host = self.endpoint(self.host, initialized=True, access=Access.READ)
        retained = self.endpoint(self.host, 16, initialized=True, access=Access.READ)
        hbm = self.endpoint(self.hbm)
        l3 = self.endpoint(self.l3)
        self.write(host, b"contents")
        self.write(retained, b"retained")
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            self.lease.validate(hbm)
        self.assertTrue(self.lease.validate(hbm, write=True))
        fences = []

        def fence(use):
            fences.extend(use.writes)
            return self.readback(use.writes[0]) == b"contents"

        result, (first,) = self.lease.execute((host,), (hbm,), self.copy, protect=(retained,), fence=fence)
        _, (second,) = self.lease.execute((first,), (l3,), self.copy, protect=(retained,), fence=fence)
        self.assertEqual(result, "copy receipt")
        self.assertEqual(fences, [first, second])
        self.assertEqual(self.readback(second), b"contents")
        self.assertEqual(self.readback(retained), b"retained")
        self.assertTrue(self.lease.validate(second))
        self.assertEqual(self.lease.allocations, (self.host, self.hbm, self.l3))
        self.assertEqual(self.lease.readback_allocations, (self.host, self.hbm, self.l3))
        with self.assertRaisesRegex(ValueError, "already used"):
            self.lease.validate(first, write=True)

    def test_shapes_permissions_and_bounds(self):
        source = self.endpoint(self.hbm, initialized=True, access=Access.READ)
        with self.assertRaises(FrozenInstanceError):
            source.offset = 8
        for field, value in (("offset", 1), ("offset", 28), ("extent", 5), ("extent", 4),
                             ("shape", (True,)), ("layout", ""), ("dtype", []), ("access", "read")):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                replace(source, **{field: value})
        for changes in ({"space": Space.HOST}, {"pool": None}, {"generation": 0}, {"capacity": 2**64}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.hbm, **changes)
        with self.assertRaises(ValueError):
            self.lease.validate(source, write=True)
        with self.assertRaises(ValueError):
            self.endpoint(self.hbm, 16, access=Access.READ)
        write_only = self.endpoint(self.hbm, 16, access=Access.WRITE)
        self.lease.execute((source,), (write_only,), self.copy)
        with self.assertRaisesRegex(ValueError, "lacks requested access"):
            self.lease.validate(write_only)

    def test_read_only_download_holds_if_completion_is_uncertain(self):
        source = self.endpoint(self.hbm, initialized=True)
        self.write(source, b"download")
        callback = lambda use: self.readback(use.reads[0])
        with self.assertRaises(ValueError):
            self.lease.execute((), (), callback, protect=(source,))
        with self.assertRaisesRegex(RuntimeError, "completion not confirmed|completion was not confirmed"):
            self.lease.execute((source,), (), callback, fence=lambda _: False)
        self.assertTrue(self.lease.held)
        self.lease.recover(lambda use: use.reads == (source,) and use.writes == ())
        self.assertEqual(self.lease.execute((source,), (), callback, fence=lambda _: True),
                         (b"download", ()))

    def test_aliases_duplicate_dependencies_and_in_place_overwrite(self):
        source = self.endpoint(self.hbm, initialized=True)
        overlapped = self.endpoint(self.hbm, 4)
        disjoint = self.endpoint(self.hbm, 16)
        remote = self.endpoint(self.l3)
        self.assertTrue(overlaps(source, overlapped))
        self.assertFalse(overlaps(source, disjoint))
        self.assertFalse(overlaps(source, remote))
        for reads, writes, protect in (((source,), (overlapped,), ()),
                                       ((source,), (disjoint,), (source,)),
                                       ((source, source), (remote,), ()),
                                       ((source,), (disjoint, disjoint), ())):
            with self.subTest(reads=reads, writes=writes, protect=protect):
                with self.assertRaisesRegex(ValueError, "aliased"):
                    self.lease.execute(reads, writes, self.copy, protect=protect)
                self.assertTrue(self.lease.validate(source))
        with self.assertRaisesRegex(ValueError, "already claimed"):
            self.endpoint(self.hbm, 4, initialized=True)
        other_space = replace(self.hbm, space=Space.L3, pool=2, owner="alias")
        with self.assertRaisesRegex(ValueError, "duplicate allocation"):
            self.lease.register(other_space, attest=lambda _: True)

    def test_fresh_overwrite_invalidates_prior_generation_and_old_tickets(self):
        initial = self.endpoint(self.hbm, initialized=True)
        stale_ticket = self.endpoint(self.hbm)
        next_write = self.endpoint(self.hbm)
        source = self.endpoint(self.l3, initialized=True)
        self.assertTrue(self.lease.validate(initial))
        self.lease.execute((source,), (next_write,), self.copy)
        with self.assertRaises(ValueError):
            self.lease.validate(initial)
        with self.assertRaises(ValueError):
            self.lease.validate(stale_ticket, write=True)
        self.assertTrue(self.lease.validate_location(initial))
        self.assertTrue(self.lease.validate(next_write))

    def test_readonly_allocation_and_readonly_range_block_destination_slots(self):
        readonly = replace(self.hbm, handle=11, access=Access.READ)
        self.lease.register(readonly, attest=lambda _: True)
        self.endpoint(readonly, initialized=True, access=Access.READ)
        view = dict(offset=16, extent=8, dtype="f32", shape=(1, 2), layout="contiguous")
        with self.assertRaisesRegex(ValueError, "allocation permission"):
            self.lease.validate_target(readonly, **view)
        with self.assertRaisesRegex(ValueError, "allocation permission"):
            self.endpoint(readonly, 16)
        original = self.endpoint(self.hbm, initialized=True, access=Access.READ)
        with self.assertRaisesRegex(ValueError, "read-only tensor extent"):
            self.lease.validate_target(self.hbm, **(view | {"offset": 4}))
        with self.assertRaisesRegex(ValueError, "read-only tensor extent"):
            self.endpoint(self.hbm, 4)
        self.assertTrue(self.lease.validate_target(self.hbm, **view))
        # Destination preflight does not claim the disjoint range.
        self.endpoint(self.hbm, 16, initialized=True)
        self.assertTrue(self.lease.validate(original))

    def test_callback_failure_fences_recovery_and_never_publishes_partial_output(self):
        initial = self.endpoint(self.hbm, initialized=True)
        target = self.endpoint(self.hbm)
        source = self.endpoint(self.host, initialized=True)
        retained = self.endpoint(self.l3, initialized=True)

        def fail(use):
            self.write(use.writes[0], b"partial!")
            with self.assertRaises(RuntimeError):
                self.lease.release(self.hbm)
            raise OSError("dispatch failed")

        with self.assertRaisesRegex(OSError, "dispatch failed"):
            self.lease.execute((source,), (target,), fail, protect=(retained,))
        self.assertTrue(self.lease.held)
        with self.assertRaises(RuntimeError):
            self.lease.release(self.hbm)
        with self.assertRaises(RuntimeError):
            self.lease.recover(lambda _: 1)
        self.assertTrue(self.lease.held)

        def confirmed(use):
            self.assertEqual(use.writes, (target,))
            return True

        self.lease.recover(confirmed)
        self.assertFalse(self.lease.held)
        for endpoint in (initial, target):
            with self.assertRaises(ValueError):
                self.lease.validate(endpoint)
        with self.assertRaises(ValueError):
            self.lease.validate(target, write=True)
        with self.assertRaisesRegex(ValueError, "already claimed"):
            self.endpoint(self.hbm, initialized=True)
        self.assertTrue(self.lease.validate(retained))
        fresh = self.endpoint(self.hbm)
        self.lease.execute((source,), (fresh,), self.copy)
        self.assertTrue(self.lease.validate(fresh))

    def test_false_fence_and_readback_mutation_fail_closed(self):
        source = self.endpoint(self.host, initialized=True)
        preserved = self.endpoint(self.l3, initialized=True)
        target = self.endpoint(self.hbm)

        def corrupt(use):
            self.copy(use)
            self.write(use.protect[0], b"changed!")

        with self.assertRaisesRegex(RuntimeError, "preserved endpoint"):
            self.lease.execute((source,), (target,), corrupt, protect=(preserved,), fence=lambda _: True)
        self.lease.recover(lambda _: True, preserved=lambda _: True)
        with self.assertRaises(ValueError):
            self.lease.validate(preserved)
        self.assertTrue(self.lease.validate(source))
        target = self.endpoint(self.hbm)
        with self.assertRaisesRegex(RuntimeError, "completion"):
            self.lease.execute((source,), (target,), self.copy, fence=lambda _: False)
        self.lease.recover(lambda _: True)
        with self.assertRaises(ValueError):
            self.lease.validate(target)

    def test_ambiguous_failure_invalidates_unverified_reads_and_protected_content(self):
        unobserved = replace(self.hbm, handle=12)
        self.lease.register(unobserved, attest=lambda _: True)
        self.memory[unobserved.key] = bytearray(unobserved.capacity)
        source = self.endpoint(unobserved, initialized=True)
        protected = self.endpoint(unobserved, 8, initialized=True)
        confirmed = self.endpoint(unobserved, 16, initialized=True)
        unrelated = self.endpoint(unobserved, 24, initialized=True)
        target = self.endpoint(self.l3)

        def corrupt(use):
            self.write(use.reads[0], b"changed!")
            self.write(use.protect[0], b"ditto!!!")

        with self.assertRaisesRegex(RuntimeError, "completion was not confirmed"):
            self.lease.execute((source,), (target,), corrupt, protect=(protected, confirmed), fence=lambda _: False)
        with self.assertRaises(RuntimeError):
            self.lease.validate(confirmed)
        self.lease.recover(lambda _: True, preserved=lambda value: value == confirmed)
        for value in (source, protected, target):
            with self.assertRaisesRegex(ValueError, "stale"):
                self.lease.validate(value)
        self.assertTrue(self.lease.validate(confirmed))
        self.assertTrue(self.lease.validate(unrelated))

    def test_reentrant_attestation_cannot_alter_lease(self):
        new = replace(self.hbm, handle=13)

        def attest(_):
            self.lease.release(self.hbm)
            return True

        with self.assertRaisesRegex(RuntimeError, "outside provider callbacks"):
            self.lease.register(new, attest=attest)
        self.assertNotIn(new, self.lease.allocations)
        self.assertTrue(self.lease.validate_location(self.hbm))
        self.lease.register(new, attest=lambda _: True)
        self.assertTrue(self.lease.validate_location(new))

    def test_location_drift_and_retired_generation(self):
        source = self.endpoint(self.hbm, initialized=True)
        target = self.endpoint(self.l3)
        resurrected = replace(self.hbm, generation=8)
        self.live[self.hbm.key] = resurrected
        dispatched = []
        with self.assertRaisesRegex(ValueError, "attest"):
            self.lease.execute((source,), (target,), dispatched.append)
        self.assertEqual(dispatched, [])
        self.live[self.hbm.key] = self.hbm
        self.lease.release(self.hbm)
        self.live[self.hbm.key] = resurrected
        with self.assertRaisesRegex(ValueError, "retired"):
            self.lease.register(self.hbm, attest=lambda _: True)
        self.lease.register(resurrected, attest=self.attest)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.lease.validate_location(source)

    def test_foreign_thread_lease_and_release_confirmation(self):
        source = self.endpoint(self.hbm, initialized=True)
        other = EndpointLease()
        other.register(self.hbm, attest=self.attest)
        foreign_source = other.endpoint(self.hbm, offset=0, extent=8, dtype="f32", shape=(1, 2),
                                        layout="contiguous", access=Access.READ, initialized=True)
        with self.assertRaises(ValueError):
            self.lease.validate(foreign_source)
        failures = []

        def foreign_thread():
            try:
                self.lease.validate(source)
            except RuntimeError as error:
                failures.append(error)

        thread = Thread(target=foreign_thread)
        thread.start()
        thread.join()
        self.assertEqual(len(failures), 1)
        failing = replace(self.hbm, handle=9)
        self.lease.register(failing, attest=lambda _: True, release=lambda _: False)
        with self.assertRaisesRegex(RuntimeError, "release"):
            self.lease.release(failing)
        with self.assertRaises(RuntimeError):
            self.lease.validate(source)
        self.lease.recover_release(lambda allocation: allocation == failing)
        self.assertNotIn(failing, self.lease.allocations)
        self.assertNotIn(failing, self.lease.readback_allocations)
        self.assertTrue(self.lease.validate(source))
