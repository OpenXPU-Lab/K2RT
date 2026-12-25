# SPDX-License-Identifier: Apache-2.0
"""Guard regions shared by resident attention and the offline split-KV runner."""
from compiler.v04.commands import View


GUARD = bytes((i * 53 + 7) & 255 for i in range(256))


def read_guarded(native, view):
    raw = native.download(view)
    if raw[:len(GUARD)] != GUARD or raw[-len(GUARD):] != GUARD:
        raise ValueError(f"guard changed at allocation {view.allocation}")
    return raw[len(GUARD):-len(GUARD)]


def poison_body(native, view):
    span = view.size - 2 * len(GUARD)
    body = View(view.owner, view.allocation, len(GUARD), span)
    native.upload(body, b"\xA5" * span)
