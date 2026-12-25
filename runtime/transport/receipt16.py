# SPDX-License-Identifier: Apache-2.0
"""Compare route-specific kernel and provider receipts at a synchronous graph boundary."""

from dataclasses import dataclass
import re


MASK = (1 << 64) - 1
SEED = 0xCBF29CE484222325
FACTOR = 0x100000001B3
ROW = re.compile(rb"flow16 1 ([01]) ([01]) ([01]) (\d{1,20}) (\d{1,20}) (\d{1,20}) ([0-9a-f]{16})\n")
UINT = re.compile(rb"0|[1-9][0-9]{0,19}")
HEX = re.compile(rb"[0-9a-f]{16}")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Receipt:
    completed: int = 0
    bytes: int = 0
    digest: int = SEED

    def advance(self, source, destination, count):
        sequence = self.completed + 1
        need(all(type(value) is int and 0 < value <= MASK for value in (source, destination, count))
             and sequence <= MASK and count <= MASK-self.bytes,
             "invalid or overflowed Flow16 receipt")
        seal = self.digest
        for value in (sequence, source, destination, count):
            seal = (seal ^ value)*FACTOR & MASK
        return Receipt(sequence, self.bytes+count, seal)

    def words(self):
        return f"{self.completed} {self.bytes} {self.digest:016x}"


def parse_kernel(row, expected_pd, *, strict=True):
    match = ROW.fullmatch(row)
    need(match is not None, "unexpected Flow16 kernel receipt format")
    pd, flag, unknown, attempted, completed, byte_count = (int(v) for v in match.groups()[:6])
    seal = int(match[7], 16)
    need(pd == expected_pd and flag == int(strict) and unknown == 0
         and attempted == completed <= MASK and byte_count <= MASK, "Flow16 engine missing, busy or held")
    need((completed > 0 and byte_count >= completed*4096 and byte_count % 4096 == 0)
         or (completed, byte_count, seal) == (0, 0, SEED), "impossible Flow16 counter extent")
    return Receipt(completed, byte_count, seal)


def parse_provider(message):
    words = message.split(b" ")
    need(len(words) == 8 and words[0] == b"END16", "unexpected Flow16 batch result")
    value = words[1]
    need(UINT.fullmatch(value) is not None, "invalid Flow16 batch ordinal")
    def row(fields):
        count, length, digest = fields
        need(UINT.fullmatch(count) is not None and UINT.fullmatch(length) is not None
             and HEX.fullmatch(digest) is not None, "invalid Flow16 expected receipt")
        receipt = Receipt(int(count), int(length), int(digest, 16))
        need(receipt.completed <= MASK and receipt.bytes <= MASK, "oversized Flow16 receipt")
        return receipt
    return int(value), (row(words[2:5]), row(words[5:8]))


def zero_receipts():
    return Receipt(), Receipt()


def confirmed_delta(before, actual, expected):
    need(len(before) == len(actual) == len(expected) == 2 and actual == expected,
         "Flow16 kernel and provider disagree")
    changes = []
    for previous, now in zip(before, actual, strict=True):
        count, size = now.completed-previous.completed, now.bytes-previous.bytes
        need((count == 0 and size == 0 and now.digest == previous.digest)
             or (count > 0 and count * 4096 <= size <= count * 131072 and size % 4096 == 0),
             "Flow16 counters regressed or have an invalid extent")
        changes.append((count, size))
    return changes
