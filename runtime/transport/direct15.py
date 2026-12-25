# SPDX-License-Identifier: Apache-2.0
"""Route proof for one outstanding synchronous graph edge per exclusive window."""

from dataclasses import dataclass


class Hold(RuntimeError):
    """The caller must retain the owner and stop issuing edges."""


@dataclass(frozen=True)
class Edge:
    source_domain: int
    destination_domain: int
    source_address: int
    destination_address: int
    length: int

    def __post_init__(self):
        extent = 1 << 64
        if (type(self.source_domain) is not int or type(self.destination_domain) is not int
                or min(self.source_domain, self.destination_domain) < 0
                or self.source_domain == self.destination_domain
                or type(self.length) is not int or not 0 < self.length < extent
                or any(type(address) is not int or not 0 < address <= extent - self.length
                       for address in (self.source_address, self.destination_address))):
            raise ValueError("invalid Direct edge extent")


@dataclass(frozen=True)
class KernelRecord:
    """A record already authenticated and decoded by the window's log adapter."""

    sequence: int
    acknowledgement: Edge | None = None
    transfer_fault: bool = False


class DirectGate:
    """Authorize, confirm and close using complete ordered kernel-log drains.

    The caller holds the exclusive window and authenticates every log record,
    including unrelated entries. The producer may issue an Edge after authorize
    succeeds. Confirm must succeed before the edge's consumer goes live.
    """

    def __init__(self, last_sequence=None):
        if last_sequence is not None and not self._valid_sequence(last_sequence):
            raise ValueError("invalid kernel cursor")
        self.last_sequence = last_sequence
        self.pending = None
        self.committed = 0
        self.closed = False
        self.failed = False

    @staticmethod
    def _valid_sequence(value):
        return type(value) is int and 0 <= value < 1 << 64

    def _hold(self, reason):
        self.failed = True
        raise Hold(reason)

    def _active(self):
        if self.failed or self.closed:
            self._hold("Direct window is unavailable")

    def _drain(self, records):
        direct = []
        try:
            for record in records:
                if (not isinstance(record, KernelRecord) or not self._valid_sequence(record.sequence)
                        or self.last_sequence is not None and record.sequence != self.last_sequence + 1):
                    self._hold("kernel log sequence is incomplete")
                self.last_sequence = record.sequence
                if record.transfer_fault:
                    self._hold("kernel reported uncertain completion")
                if record.acknowledgement is not None:
                    if not isinstance(record.acknowledgement, Edge):
                        self._hold("kernel acknowledgement contains an invalid extent")
                    direct.append(record.acknowledgement)
        except Hold:
            raise
        except Exception as error:
            self.failed = True
            raise Hold("kernel log read failed") from error
        return direct

    def authorize(self, sequence, edge, records):
        self._active()
        if self.pending is not None or type(sequence) is not int or sequence != self.committed + 1:
            self._hold("two submissions or an out-of-order edge")
        if not isinstance(edge, Edge) or self._drain(records):
            self._hold("invalid request or unsolicited Direct completion")
        self.pending = sequence, edge

    def confirm(self, sequence, sdk_status, records):
        self._active()
        if self.pending is None or type(sequence) is not int or sequence != self.pending[0]:
            self._hold("receipt has no matching submission")
        if type(sdk_status) is not int or sdk_status:
            self._hold("SDK reported uncertain completion")
        if self._drain(records) != [self.pending[1]]:
            self._hold("expected one exact kernel acknowledgement")
        self.committed += 1
        self.pending = None

    def close(self, records):
        self._active()
        if self.pending is not None or self._drain(records):
            self._hold("cannot retire an unresolved Direct edge")
        self.closed = True
        return self.committed
