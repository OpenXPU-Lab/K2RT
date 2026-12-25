from dataclasses import replace
from unittest import TestCase

from .commands import Copy, Launch, View, Wait
from .graph7 import COPY_CHUNK, COPY_READ, COPY_WRITE, ORDINARY, overlap_schedule
from .matrix import FC


INBOUND = Copy(View(0, 0, 0, 64), View(1, 1, 0, 64))
OUTBOUND = Copy(View(1, 1, 64, 64), View(0, 0, 64, 64))
LOCAL, PEER = Launch(0, FC, ()), Launch(1, FC, ())
COMMANDS = (LOCAL, Wait(0), INBOUND, LOCAL, PEER, Wait(0), Wait(1), OUTBOUND)


def owner_events(commands, operations, owner):
    trace = []
    for index, stage in operations:
        command = commands[index]
        if isinstance(command, Copy):
            if owner == command.source.owner and stage in (COPY_READ, ORDINARY):
                trace.append((index, COPY_READ))
            if owner == command.destination.owner and stage in (COPY_WRITE, ORDINARY):
                trace.append((index, COPY_WRITE))
        elif owner == command.owner:
            trace.append((index, ORDINARY))
    return trace


class OverlapScheduleTest(TestCase):
    def test_moves_halves_without_reordering_either_domain(self):
        schedule = overlap_schedule(COMMANDS)
        self.assertEqual(schedule.operations, ((0, ORDINARY), (1, ORDINARY), (2, COPY_READ), (3, ORDINARY),
                                               (2, COPY_WRITE), (4, ORDINARY), (6, ORDINARY), (7, COPY_READ),
                                               (5, ORDINARY), (7, COPY_WRITE)))
        for owner in (0, 1):
            baseline = tuple((index, ORDINARY) for index in range(len(COMMANDS)))
            self.assertEqual(owner_events(COMMANDS, schedule.operations, owner), owner_events(COMMANDS, baseline, owner))
        self.assertEqual(schedule.counts, dict(early_primary_copies=1, early_primary_launches=1,
                                               early_primary_matrix_commands=1, late_destination_waits=1,
                                               overlap_copy_bytes=128))

    def test_oversize_transfer_remains_whole(self):
        size = COPY_CHUNK + 64
        huge = Copy(replace(INBOUND.source, size=size), replace(INBOUND.destination, size=size))
        commands = (LOCAL, Wait(0), huge, LOCAL, PEER, Wait(0), Wait(1))
        self.assertEqual(overlap_schedule(commands).operations, tuple((i, ORDINARY) for i in range(len(commands))))

    def test_invalid_order_and_foreign_buffer_are_rejected(self):
        invalid = (
            (LOCAL, INBOUND, Wait(0)),
            (LOCAL,),
            (Wait(0),),
            (Launch(0, FC, (INBOUND.destination,)), Wait(0)),
            (replace(INBOUND, destination=replace(INBOUND.destination, size=1)),),
            (replace(INBOUND, destination=replace(INBOUND.destination, owner=0)),),
        )
        for commands in invalid:
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                overlap_schedule(commands)
