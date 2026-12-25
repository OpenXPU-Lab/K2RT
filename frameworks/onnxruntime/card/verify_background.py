"""Version-four ORT deployment gate. Paired requests may share an owner."""
from pathlib import Path
import sys
if __package__:
    from . import verify_parallel
else:
    import verify_parallel


def verify(folder,profile,stage):
    q=verify_parallel.verify(Path(folder),profile,stage)
    if "growth" not in q:
        raise ValueError("v4 record required")
    return q


if __name__=="__main__":
    result=verify(*sys.argv[1:])
    print("PASS",result["profile"],result["stage"],result["calls"],result["correct"],result["rows"])
