"""Extract the pinned v0.4 real projection fixture in the machine workspace."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from examples.kl1_v04 import archives, workers


def main(root, weights):
    reference = json.loads(archives.checked(root / "reference" / "run.json", archives.REFERENCE))
    archives.require(reference["weights_sha256"] == archives.WEIGHTS and
                     reference["backend"] == "direct_float64_oracle", "reference provenance")
    out = root / "residual"
    out.mkdir()
    with weights.open("rb") as source:
        first = os.fstat(source.fileno())
        archives.require(first.st_size == reference["weight_bytes"] and
                         archives.file_hash(source) == archives.WEIGHTS, "full model SHA")
        shared = None
        for mode, t in (("decode", 1), ("prefill", 28)):
            layout = workers.fixture_plan(0, mode, bytes(64), lambda *_: ())
            data, _ = workers.fixture_data(root / "assets", source, mode, reference, layout)
            w, x, _ = [payload for _, payload in data]
            archives.require(len(w) == 2048 * 64 * 34 and len(x) == t * 2048 * 4, "real projection extent")
            if shared is None:
                shared = w
                (out / "w.q8").write_bytes(w)
            else:
                archives.require(w == shared, "real shapes must share the same source weights")
            (out / f"x{t}.f32").write_bytes(x)
        last = os.fstat(source.fileno())
        archives.require((first.st_ino, first.st_size, first.st_mtime_ns) ==
                         (last.st_ino, last.st_size, last.st_mtime_ns), "source changed during read")
    files = ("w.q8", "x1.f32", "x28.f32")
    record = dict(model_sha256=archives.WEIGHTS, tensor="blk.0.attn_q.weight",
                  fixture="v04 archived layer-0 embedding followed by host RMSNorm",
                  token_ids=dict(decode=[reference["greedy"][0]], prefill=reference["prompt"]),
                  sha256={name: sha256((out / name).read_bytes()).hexdigest() for name in files})
    (out / "fixture.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="ascii")


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))
