# SPDX-License-Identifier: Apache-2.0
"""Strict fixed-window TSV, byte and metric validation."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct


from .contracts import MINI

CORPUS = MINI["corpus"]
PROTOCOL = MINI["protocol"]
METRICS = ("nll_cpu", "nll_arm", "kl_sum", "top1_agree", "max_abs", "sq_error_sum")
HEADER = b"chunk\tposition\ttarget_position\tnll_cpu\tnll_arm\tkl_cpu_arm\ttop1_agree\tmax_abs\tsq_error_sum\n"
HEX = re.compile(r"[0-9a-f]{64}\Z")
NUMERIC = re.compile(rb"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


@dataclass(frozen=True)
class Shape:
    tokens: int
    vocab: int
    bos: int
    sequence: str

    @property
    def chunks(self):
        return self.tokens // 512

    def meta(self, first, n):
        return f"{self.tokens} {self.vocab} 512 {first} {n} {self.bos}\n".encode("ascii")

    def summary(self, first, n):
        return dict(total_tokens=self.tokens, vocab=self.vocab, ctx=512, first_chunk=first, n_chunks=n,
                    add_bos=self.bos, count=255*n, logit_count=255*n*self.vocab)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def pin(value, label):
    need(type(value) is str and HEX.fullmatch(value), f"invalid {label} SHA256")
    return value


def integer(value, label, lo, hi):
    need(type(value) is int and lo <= value <= hi, f"invalid {label}")
    return value


def metric(value, label):
    need(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"invalid {label}")
    return float(value)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def ordinary(path):
    need(path.is_file() and not path.is_symlink(), f"expected ordinary {path.name}")
    return path


def snapshot(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def hash_file(path, size=None):
    sha = hashlib.sha256()
    info = ordinary(path).stat()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        need(stat.S_ISREG(before.st_mode) and (size is None or before.st_size == size), "unexpected digest input extent")
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
        after = os.fstat(stream.fileno())
        # Windows fstat and path.stat can expose device/inode through different APIs.
        need(snapshot(before) == snapshot(after) and snapshot(info) == snapshot(path.stat()) and
             (os.name == "nt" or snapshot(before) == snapshot(info)), "digest input changed during read")
    return sha.hexdigest()


def unique(items):
    value = {}
    for key, item in items:
        need(key not in value, f"duplicate JSON field {key}")
        value[key] = item
    return value


def no_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def read_json(path, expected_sha):
    path = ordinary(path)
    need(path.stat().st_size < 8 << 20, "metadata input too large")
    blob = path.read_bytes()
    need(digest(blob) == pin(expected_sha, path.name), f"wrong {path.name} SHA256")
    return json.loads(blob, object_pairs_hook=unique, parse_constant=no_constant)


def fields(value, keys, label):
    need(type(value) is dict and set(value) == set(keys.split()), f"unexpected {label} fields")


class Sum:
    def __init__(self):
        self.sum = self.error = 0.0

    def add(self, value):
        merged = self.sum + value
        if abs(self.sum) >= abs(value):
            self.error += (self.sum - merged) + value
        else:
            self.error += (value - merged) + self.sum
        self.sum = merged

    def value(self):
        return metric(self.sum + self.error, "compensated sum")


def check_squares(max_abs, squared, values):
    lower = max_abs * max_abs
    need(math.isfinite(lower) and squared >= lower*(1-1e-10) and squared <= values*lower*(1+1e-10),
         "squared error disagrees with max absolute error")


def read_positions(path, shape, first, n, *, observe=None):
    """Read one position TSV exactly once using constant row working space."""
    ranges = ("nll_cpu", "nll_arm", "kl_sum", "sq_error_sum")
    sums = {key: Sum() for key in ranges}
    raw_sha, cpu_sha, arm_sha = (hashlib.sha256() for _ in range(3))
    maximum = agreements = 0
    with ordinary(path).open("rb") as stream:
        header = stream.readline(512)
        need(header == HEADER, "wrong TSV header")
        raw_sha.update(header)
        for index in range(255*n):
            line = stream.readline(512)
            need(line.endswith(b"\n") and len(line) < 512, "missing or oversized TSV row")
            raw_sha.update(line)
            chunk, pos = first + index//255, 256 + index%255
            expected = f"{chunk}\t{pos}\t{chunk*512 + pos + 1}\t".encode("ascii")
            need(line.startswith(expected), "wrong TSV target position")
            row = line[len(expected):-1].split(b"\t")
            need(len(row) == 6 and row[3] in (b"0", b"1") and all(NUMERIC.fullmatch(x) for x in row),
                 "malformed TSV metrics")
            cpu, arm, kl, agree, max_abs, squared = (metric(float(x), "position metric") for x in row)
            check_squares(max_abs, squared, shape.vocab)
            if observe is not None:
                observe(chunk, pos, cpu, arm, kl, bool(agree), max_abs, squared)
            cpu_sha.update(struct.pack("<d", cpu))
            arm_sha.update(struct.pack("<d", arm))
            maximum = max(maximum, max_abs)
            agreements += int(agree)
            for key, value in zip(ranges, (cpu, arm, kl, squared)):
                sums[key].add(value)
        need(not stream.read(1), "extra TSV target")
    result = {key: acc.value() for key, acc in sums.items()}
    result.update(top1_agree=agreements, max_abs=maximum)
    return result, raw_sha.hexdigest(), cpu_sha.hexdigest(), arm_sha.hexdigest()


def validate_metrics(data, n, vocab):
    for key in METRICS:
        if key == "top1_agree":
            integer(data[key], key, 0, n*255)
        else:
            metric(data[key], key)
    check_squares(data["max_abs"], data["sq_error_sum"], n*255*vocab)


def match_metrics(data, computed):
    for key in METRICS:
        if key in ("top1_agree", "max_abs"):
            need(data[key] == computed[key], f"TSV {key} mismatch")
        else:
            need(math.isclose(data[key], computed[key], rel_tol=5e-13, abs_tol=5e-14), f"TSV {key} mismatch")


def check_ppl(nll, count, value):
    ppl = metric(value, "upstream PPL")
    need(ppl >= 1, "upstream PPL below one")
    stable = math.exp(nll / count)
    need(abs(stable - ppl) <= .000055 + 2e-6*ppl, "upstream rounded PPL disagrees with reducer")
