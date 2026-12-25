"""Installed SDK aliases for the two original resident MLP commands."""
from pathlib import Path
import sys

_entry = Path(__file__).resolve()
if _entry.name in ("run.py", "verify.py"):
    sys.path.insert(0, str(_entry.parents[2] / "frameworks/torch"))
    if _entry.name == "run.py":
        from run_resident import *
    else:
        from verify_resident import *

    if __name__ == "__main__":
        main()
elif __name__ == "__main__":
    raise SystemExit("install this alias as run.py or verify.py")
