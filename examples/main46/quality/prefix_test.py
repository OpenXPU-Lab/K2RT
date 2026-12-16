# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from client import quality

root = Path(__file__).resolve().parent
runs = json.loads((root / "prefix46.json").read_bytes())
if not __debug__:
    raise RuntimeError("assertions required")
for target, hits in [(128, 96), (512, 480)]:
    for role in ["cold", "reuse"]:
        name = f"ctx{target}-{role}"
        goal = json.loads((root / "fixtures" / (name + ".json")).read_bytes())["goal"]
        a, b = (runs[m][name] for m in ("checkpoints", "disabled"))
        assert a["reused"] == (hits if role == "reuse" else 0) and b["reused"] == 0
        assert a["tokens"] == b["tokens"] and a["ids_sha256"] == b["ids_sha256"]
        for row in a, b:
            result = quality(row["text"], goal["answer_words"])
            assert result["codes_ordered"] == row["codes_ordered"] is True
            assert result["exact"] == row["exact"] is False
print("MAIN46 prefix matched; strict retrieval still fails")
