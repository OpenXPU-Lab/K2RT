# SPDX-License-Identifier: Apache-2.0
"""Offline owner-local image identity checks for the v04 binding contract."""

from dataclasses import dataclass
from hashlib import sha256

from ..portfolio import pin
from ..v04.commands import BUFFER, U32, U64


_UINT32_END = 1 << 32


@dataclass(frozen=True)
class Entry:
    """An image entry point and its ordered native argument ABI."""

    symbol: str
    engine: str
    pc: int
    clusters: int
    cores: int
    kinds: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.symbol) is not str or not self.symbol.strip() or "\0" in self.symbol:
            raise ValueError("entry requires a nonempty native symbol without NUL")
        self.symbol.encode("utf-8")
        if type(self.engine) is not str or self.engine not in ("cl", "sdnn"):
            raise ValueError("unknown entry engine")
        if type(self.pc) is not int or not 0 <= self.pc < _UINT32_END or self.pc % 4:
            raise ValueError("entry PC must be a four-byte-aligned uint32")
        if (type(self.clusters) is not int or not 1 <= self.clusters <= 4
                or type(self.cores) is not int or not 1 <= self.cores <= 16):
            raise ValueError("invalid entry cluster or core count")
        if (type(self.kinds) is not tuple or len(self.kinds) > 16
                or any(type(kind) is not int or kind not in (BUFFER, U32, U64) for kind in self.kinds)):
            raise ValueError("invalid entry argument ABI")


@dataclass(frozen=True)
class Binding:
    """One owner and entry with the digest of the exact uploaded bytes."""

    owner: int
    entry: Entry
    upload_sha256: str

    def __post_init__(self) -> None:
        if type(self.owner) is not int or not 0 <= self.owner < _UINT32_END:
            raise ValueError("binding owner must be a uint32")
        if not isinstance(self.entry, Entry) or not pin(self.upload_sha256):
            raise ValueError("binding requires an entry and an upload SHA-256")


def check_bindings(required: tuple[Binding, ...], *, resident: tuple[Binding, ...] = ()) -> None:
    """Reject a conflicting registration under an owner and symbol.

    Resident entries participate in the same owner-local namespace. Repeating
    an identical binding is valid. Process-wide mixed-engine restrictions
    and image admission are outside this descriptor check.
    """
    if type(required) is not tuple or type(resident) is not tuple:
        raise ValueError("expected required and resident binding tuples")
    registered = {}
    for group in (resident, required):
        for binding in group:
            if not isinstance(binding, Binding):
                raise ValueError("expected a binding")
            key = (binding.owner, binding.entry.symbol)
            if registered.setdefault(key, binding) != binding:
                raise ValueError(f"conflicting image binding for owner {key[0]}: {key[1]}")


def check_bound(expected: Binding, observed: Binding) -> None:
    """Require a matching independently observed binding identity."""
    if not isinstance(expected, Binding) or not isinstance(observed, Binding) or expected != observed:
        raise ValueError("observed binding does not match expected identity")


def check_payload(binding: Binding, *, image_sha256: str, raw: bytes, upload: bytes) -> None:
    """Check the original machine code and upload bytes against independent pins.

    The upload may include padding. This check does not derive either payload
    from the other.
    """
    if not isinstance(binding, Binding):
        raise ValueError("expected a binding")
    if type(raw) is not bytes or not raw or type(upload) is not bytes or not upload:
        raise ValueError("raw image and upload must be nonempty bytes")
    if not pin(image_sha256) or sha256(raw).hexdigest() != image_sha256:
        raise ValueError("raw image SHA-256 mismatch")
    if sha256(upload).hexdigest() != binding.upload_sha256:
        raise ValueError("upload SHA-256 mismatch")
