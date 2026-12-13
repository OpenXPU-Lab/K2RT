# SPDX-License-Identifier: Apache-2.0
"""Compact D128 segment headers and contiguous planes of weighted channels."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from tensor.kl1_hpc_split128.contract import HEAD_BYTES, STATE, require
from tensor.kl1_hpc_split128_many.contract import splits_for


STRIPE_SHIFTS = (2, 3)
HEADER_BYTES = 64


def sources():
    return {stage: sha256(Path(__file__).with_name(stage + ".xpu").read_bytes()).hexdigest() for stage in ("split", "merge")}


@dataclass(frozen=True)
class Layout:
    queries: int
    heads: int
    shift: int
    stripe_shift: int

    def __post_init__(self):
        require(type(self.queries) is int and 1 <= self.queries <= 32 and type(self.heads) is int
                and self.heads in (1, 4) and type(self.stripe_shift) is int and self.stripe_shift in STRIPE_SHIFTS,
                "D128 striped merge shape")
        splits_for(self.shift)

    @property
    def splits(self):
        return splits_for(self.shift)

    @property
    def jobs(self):
        return self.queries * self.heads * self.splits

    @property
    def stripes(self):
        return 1 << self.stripe_shift

    @property
    def stripe_bytes(self):
        return HEAD_BYTES // self.stripes

    @property
    def size(self):
        return self.jobs * STATE.size

    def header(self, job):
        require(0 <= job < self.jobs, "D128 segment header extent")
        return job * HEADER_BYTES

    def plane(self, head, stripe):
        require(0 <= head < self.queries * self.heads and 0 <= stripe < self.stripes, "D128 body plane extent")
        return self.jobs * HEADER_BYTES + (head * self.stripes + stripe) * self.splits * self.stripe_bytes

    def body(self, job, stripe):
        require(0 <= job < self.jobs, "D128 segment body extent")
        head, split = divmod(job, self.splits)
        return self.plane(head, stripe) + split * self.stripe_bytes

    def ordered_state(self, payload):
        require(len(payload) == self.size, "D128 striped scratch payload extent")
        out = bytearray()
        for job in range(self.jobs):
            for stripe in range(self.stripes):
                at = self.body(job, stripe)
                out.extend(payload[at:at + self.stripe_bytes])
            head = self.header(job)
            out.extend(payload[head:head + HEADER_BYTES])
        return bytes(out)
