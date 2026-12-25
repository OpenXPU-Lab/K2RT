# SPDX-License-Identifier: Apache-2.0
"""Rank whole native deployments at a single reproduced request boundary."""
from dataclasses import dataclass
from math import isfinite, fsum
from typing import Iterable


@dataclass(frozen=True)
class Observation:
    recipe: str
    request: str
    output: str
    geometry: tuple[tuple[int, int, int], ...]
    threads: int
    prompt: int
    reused: int
    generated: int
    wall_ms: float

    def __post_init__(self):
        for key in (self.recipe, self.request, self.output):
            if not isinstance(key, str) or not key:
                raise ValueError("missing measurement identity")
        for n in (self.threads, self.prompt, self.generated):
            if type(n) is not int or n <= 0:
                raise ValueError("invalid execution dimensions")
        if type(self.reused) is not int or not 0 <= self.reused < self.prompt:
            raise ValueError("invalid reused token count")
        if type(self.wall_ms) not in (float, int) or not isfinite(self.wall_ms) or self.wall_ms <= 0:
            raise ValueError("invalid wall time")
        if type(self.geometry) is not tuple or not self.geometry:
            raise ValueError("missing request geometry")
        seen = self.reused
        for tile in self.geometry:
            if type(tile) is not tuple or len(tile) != 3 or any(type(v) is not int or v <= 0 for v in tile):
                raise ValueError("invalid execution geometry")
            rows, visible, slots = tile
            if seen < self.prompt:
                if seen + rows > self.prompt:
                    raise ValueError("crossed prompt boundary")
            elif rows != 1:
                raise ValueError("single-stream autoregressive row required")
            seen += rows
            if visible != seen or visible > slots:
                raise ValueError("non-contiguous or truncated visibility")
        if seen != self.prompt + self.generated - 1:
            raise ValueError("incomplete execution")

    def boundary(self):
        return (self.request, self.output, self.geometry, self.threads,
                self.prompt, self.reused, self.generated)


def rank(observations: Iterable[Observation]) -> tuple[tuple[str, float], ...]:
    """Each option must cover the same ordered observations, including outputs.

    All I/O and waits are already part of the request. Adding stage times
    here would count nested and overlapping operations more than once.
    Capacity and numeric checks belong to admission, before any submission.
    """
    groups = {}
    for row in observations:
        groups.setdefault(row.recipe, []).append(row)
    boundaries = {tuple(s.boundary() for s in rows) for rows in groups.values()}
    if len(boundaries) != 1:
        raise ValueError("unmatched request, output or execution geometry")
    stats = [(name, fsum(s.wall_ms for s in rows)) for name, rows in groups.items()]
    return tuple(sorted(stats, key=lambda item: item[1]))
