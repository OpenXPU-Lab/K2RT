# SPDX-License-Identifier: Apache-2.0
"""Check that inherited Linux file descriptions hold the full hardware locks."""

import os
from pathlib import Path
import re
import stat


EXCLUSIVE_FLOCK = re.compile(
    r"lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+-?\d+\s+([0-9a-fA-F]+):([0-9a-fA-F]+):(\d+)\s+0\s+EOF"
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def held_locks(args):
    require(args.lock_fds is not None and args.lock_paths is not None
            and len(args.lock_fds) == len(args.lock_paths) == 2,
            "live workload requires both inherited controller locks")
    checked = set()
    for fd, path in zip(args.lock_fds, args.lock_paths, strict=True):
        inherited, expected = os.fstat(fd), path.stat()
        birth = inherited.st_dev, inherited.st_ino
        require(stat.S_ISREG(inherited.st_mode) and birth == (expected.st_dev, expected.st_ino),
                "controller lock identity")
        try:
            fdinfo = Path(f"/proc/self/fdinfo/{fd}").read_text(encoding="ascii")
        except (OSError, UnicodeError) as error:
            raise ValueError("controller lock fdinfo unavailable") from error
        owner = os.major(inherited.st_dev), os.minor(inherited.st_dev), inherited.st_ino
        matches = [match for line in fdinfo.splitlines() if (match := EXCLUSIVE_FLOCK.fullmatch(line))]
        require(any((int(m[1], 16), int(m[2], 16), int(m[3])) == owner for m in matches),
                "inherited controller FD lacks an exclusive FLOCK ADVISORY WRITE")
        checked.add(birth)
    require(len(checked) == 2, "controller lock alias")
