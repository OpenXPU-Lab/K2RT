"""A local process barrier for separately owned native model requests."""

import json
import os
from time import monotonic, perf_counter_ns, sleep


def publish(path, record):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8") as file:
        json.dump(record, file, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def await_record(path, timeout):
    stop = monotonic() + timeout
    while monotonic() < stop:
        if (path.parent / "abort.json").is_file():
            raise RuntimeError("data-parallel barrier aborted by the coordinator")
        if path.is_file():
            return json.loads(path.read_bytes())
        sleep(.01)
    raise TimeoutError(f"data-parallel barrier timed out at {path.name}")


class ModelBarrier:
    def __init__(self, directory, owner, timeout):
        self.directory, self.owner, self.timeout = directory, owner, timeout

    def begin(self, repeat):
        publish(self.directory / f"ready-{repeat}-{self.owner}.json",
                dict(pd=self.owner, pid=os.getpid(), ready_ns=perf_counter_ns()))
        record = await_record(self.directory / f"go-{repeat}.json", self.timeout)
        ahead = record["start_ns"] - perf_counter_ns()
        if ahead > 0:
            sleep(ahead / 1e9)
        if (self.directory / "abort.json").is_file():
            raise RuntimeError("data-parallel barrier aborted before submission")

    def finish(self, repeat, timing):
        publish(self.directory / f"completed-{repeat}-{self.owner}.json", dict(pd=self.owner, **timing))
        await_record(self.directory / f"verify-{repeat}.json", self.timeout)
