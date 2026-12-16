"""Verify the public inventory and run the component replay without a device."""
import hashlib
import json
from pathlib import Path

from replay_portfolio import run

root=Path(__file__).resolve().parent
pins=json.loads((root/"manifest.json").read_bytes())
files={f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
       for f in sorted(root.rglob("*")) if f.is_file() and f.name!="manifest.json" and "__pycache__" not in f.parts}
if files!=pins:
    raise SystemExit("source or evidence inventory mismatch")
expected=json.loads((root/"portfolio-replay.json").read_bytes())
if json.loads(json.dumps(run()))!=expected:
    raise SystemExit("component replay drift")
print(f"verified {len(files)} public files and two component decision records")
