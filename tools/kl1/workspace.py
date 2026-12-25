# SPDX-License-Identifier: Apache-2.0
"""Scratch space for synchronous, single-controller host builds."""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Thread

MIB = 1 << 20


@contextmanager
def scratch(*, parent=None, reserve=96*MIB):
    """Use only a directory we create. Never sweep siblings or follow links.

    Build tools are children of this process. Each build consumes and releases
    its own cache. Parallel builds should run in separate processes.
    """
    with tempfile.TemporaryDirectory(prefix="k2rt-build-", dir=parent) as name:
        root = Path(name).resolve(strict=True)
        if shutil.disk_usage(root).free < reserve:
            raise OSError("insufficient free space for the build")
        cache = root / "cache"
        temp = root / "tmp"
        cache.mkdir()
        temp.mkdir()
        overrides = {"TMPDIR": str(temp), "TMP": str(temp), "TEMP": str(temp),
                     "XDG_CACHE_HOME": str(cache), "CCACHE_DISABLE": "1",
                     "CARGO_INCREMENTAL": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        old = {k: os.environ.get(k) for k in overrides}
        try:
            os.environ.update(overrides)
            yield root
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def run_host(argv, *, cwd, env=None, capture=False, limit=MIB, expected_stderr=None):
    """Drain all compiler output, preserving a bounded suffix and full digest.

    Machine-readable output must fit in full. Never return a truncated receipt.
    For host compilers only. A device supervisor must keep its own evidence.
    """
    if not 0 < limit <= 16*MIB:
        raise ValueError("diagnostic limit")
    tail = bytearray()
    hasher = sha256()
    total = 0
    separate = expected_stderr is not None
    if separate and (not capture or type(expected_stderr) is not bytes or len(expected_stderr) > limit):
        raise ValueError("invalid loader diagnostic contract")
    stderr_ok = []

    def check_stderr(stream):
        # Keep draining after a mismatch so a full error pipe cannot stall stdout.
        offset = 0
        matched = True
        for chunk in iter(lambda: stream.read(65536), b""):
            matched &= chunk == expected_stderr[offset:offset + len(chunk)]
            offset += len(chunk)
        stderr_ok.append(matched and offset == len(expected_stderr))

    with subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE if separate else subprocess.STDOUT) as proc:
        if separate:
            reader = Thread(target=check_stderr, args=(proc.stderr,))
            reader.start()
        for block in iter(lambda: proc.stdout.read(65536), b""):
            total += len(block)
            hasher.update(block)
            tail.extend(block)
            if len(tail) > limit:
                del tail[:-limit]
        rc = proc.wait()
        if separate:
            reader.join()
            if stderr_ok != [True]:
                raise ValueError("unexpected loader diagnostics")
    if total > limit:
        print(f"build output bytes={total} sha256={hasher.hexdigest()} tail={limit}",
              file=sys.stderr)
    if rc or not capture:
        if tail:
            sys.stderr.buffer.write(tail)
            sys.stderr.buffer.flush()
    if rc:
        raise subprocess.CalledProcessError(rc, argv, output=bytes(tail))
    if capture:
        if total > limit:
            raise OverflowError("incomplete tool receipt")
        return bytes(tail)
