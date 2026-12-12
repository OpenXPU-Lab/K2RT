"""Model-independent KL1 application verification and evidence helpers."""

from collections import Counter
from hashlib import sha256
import json
import os
from time import perf_counter_ns, time_ns

from compiler.v04.commands import Copy, Launch, View, Wait

from .native import counter_delta


FEATURES = frozenset({"kl1.cl4.core16", "kl1.le", "kl1.global.dma"})
GUARD = bytes((29 * i + 19) % 256 for i in range(64))


def require(condition, error):
    if not condition:
        raise ValueError(error)


def checked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path}")
    return data


def file_hash(file):
    digest = sha256()
    while data := file.read(8 << 20):
        digest.update(data)
    return digest.hexdigest()


class Ledger:
    def __init__(self, out):
        self.path = out
        out.mkdir()
        self.file = (out / "events.jsonl").open("x", encoding="utf-8", buffering=1)

    def add(self, event, **fields):
        row = dict(event=event, run_id=self.path.name, unix_ns=time_ns(), **fields)
        encoded = json.dumps(row, sort_keys=True, allow_nan=False)
        print(encoded, flush=True)
        self.file.write(encoded + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())


def parse_grants(path, expected):
    data = path.read_bytes()
    grants = json.loads(data)
    require(isinstance(grants, list) and grants, "expected an array of live device grants")
    keys = set(("pd", "ordinal", "generation", "pci", "model"))
    require(all(isinstance(g, dict) and g.keys() == keys for g in grants), "malformed device grant")
    require(all(all(type(v) is int for v in g.values()) and 0 <= g["ordinal"] < 2**31
                  and g["pd"] in (0, 1) and 0 < g["generation"] < 2**64 and 0 <= g["pci"] < 2**32
                  and 0 <= g["model"] < 2**64 for g in grants), "out-of-range device grant")
    grants = [g for g in grants if g["pd"] in expected]
    require(len(grants) == len(expected) and {g["pd"] for g in grants} == expected
              and len({g["ordinal"] for g in grants}) == len(grants),
              "grant does not cover requested distinct owners")
    return sorted(grants, key=lambda g: g["pd"]), sha256(data).hexdigest()


def plan_counts(commands):
    commands = tuple(commands)
    launches = Counter()
    for cmd in commands:
        if isinstance(cmd, Launch):
            launches[f"{cmd.owner}:{cmd.kernel.symbol}"] += cmd.arguments[-1] if cmd.kernel.symbol=="xdnn_i8_products" else 1
    return dict(launches=dict(launches), launch_count=sum(launches.values()),
                waits=sum(isinstance(cmd, Wait) for cmd in commands),
                copy_bytes=sum(cmd.source.size for cmd in commands if isinstance(cmd, Copy)))


def fence_each_launch(commands):
    timed = []
    for cmd in commands:
        if isinstance(cmd, Launch):
            timed.extend((cmd, Wait(cmd.owner)))
        elif isinstance(cmd, Copy):
            timed.append(cmd)
    return tuple(timed)


def timeline(native, commands):
    """Keep every queue fence and transfer in the original compiled order.

    Separate an entire dependency wave from subsequent host-bridged copies.
    A wave is wall time including both streams, never a sum of device times.
    """
    groups = []
    i = 0
    while i < len(commands):
        start = i
        if isinstance(commands[i], Copy):
            while i < len(commands) and isinstance(commands[i], Copy):
                i += 1
            part = commands[start:i]
            meta = dict(kind="bridge", count=len(part), payload=sum(c.source.size for c in part))
        else:
            active = set()
            launches = []
            while i<len(commands):
                cmd = commands[i]
                i += 1
                if isinstance(cmd,Launch):
                    active.add(cmd.owner)
                    launches.append([cmd.owner,cmd.kernel.symbol,[v for v in cmd.arguments if type(v) is int]])
                else:
                    require(isinstance(cmd,Wait) and cmd.owner in active,"invalid timeline dependency")
                    active.remove(cmd.owner)
                    if not active:
                        break
            require(not active,"unjoined timeline")
            part = commands[start:i]
            meta = dict(kind="wave", launches=launches)
        groups.append((part,meta))
    records = []
    begin = perf_counter_ns()
    for part,meta in groups:
        baseline = native.report()
        start = perf_counter_ns()
        native.execute(part)
        elapsed = perf_counter_ns()-start
        records.append(dict(sequence=len(records),host_elapsed_ns=elapsed,
                            counters=counter_delta(baseline,native.report()),**meta))
    return perf_counter_ns()-begin, records


def timed_execute(native, commands, trace):
    if trace == "wave":
        return timeline(native,commands)
    begin = perf_counter_ns()
    records = []
    if not trace:
        native.execute(commands)
        return perf_counter_ns() - begin, records
    pos = 0
    while pos < len(commands):
        cmd = commands[pos]
        if isinstance(cmd, Launch):
            require(commands[pos + 1] == Wait(cmd.owner), "operation timing requires a dedicated wait")
            end = pos + 2
            info = dict(kind="launch", pd=cmd.owner, symbol=cmd.kernel.symbol,
                        pointers=[vars(v) for v in cmd.arguments if isinstance(v, View)],
                        scalars=[value for value in cmd.arguments if type(value) is int])
        else:
            require(isinstance(cmd, Copy), "unexpected diagnostic command")
            end = pos + 1
            info = dict(kind="host_staged_copy", source=vars(cmd.source), destination=vars(cmd.destination))
        baseline = native.report()
        start = perf_counter_ns()
        native.execute(commands[pos:end])
        elapsed = perf_counter_ns() - start
        records.append(dict(sequence=len(records), host_elapsed_ns=elapsed,
                            counters=counter_delta(baseline, native.report()), **info))
        pos = end
    return perf_counter_ns() - begin, records


def byte_delta(report, expected, *, h2d, d2h):
    require(report["launches"] == report["launch_attempts"] == expected["launch_count"], "incomplete native submission")
    require(report["copy_bytes"] == expected["copy_bytes"] and report["waits"] == expected["waits"],
              "copy or kernel-tail wait coverage disagrees with the prepared commands")
    require(report["h2d_bytes"] == h2d + expected["copy_bytes"] and
              report["d2h_bytes"] == d2h + expected["copy_bytes"], "transfer ledger mismatch")


def check_guards(native, views, journal):
    values = [native.download(view).hex() for view in views]
    passed = all(value == GUARD.hex() for value in values)
    journal.add("guards", passed=passed, guards=[dict(view=vars(view), bytes=value)
                                                for view, value in zip(views, values, strict=True)])
    require(passed, "an allocation guard was modified")
