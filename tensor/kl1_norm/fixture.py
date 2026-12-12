"""Freeze the first-layer MiniCPM attention-norm arguments on the CPU."""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

from examples.kl1_v04 import archives
from examples.model_v02.model import Checkpoint
from examples.model_v02.oracle import Oracle


def main(output, weights, reference):
    with weights.open("rb") as handle:
        archives.require(archives.file_hash(handle) == archives.WEIGHTS, "frozen model SHA")
    run = json.loads(archives.checked(reference / "run.json", archives.REFERENCE))
    model = Checkpoint(weights)
    oracle = Oracle(model)
    cfg = oracle.config
    archives.require(cfg.hidden == 2048, "model width")
    output.mkdir()
    weight = oracle.weight_rows("blk.0.attn_norm.weight", slice(None)).astype("<f4")
    gamma = weight.tobytes()
    (output / "gamma.f32").write_bytes(gamma)
    metadata = dict(model_sha256=archives.WEIGHTS, reference_sha256=archives.REFERENCE,
                    gamma_sha256=sha256(gamma).hexdigest(), inputs={})
    for index, label in enumerate(("prefill", "decode")):
        spec = run["calls"][index]
        tokens = np.asarray(spec["inputs"], dtype="i8")
        pos = np.arange(spec["past"], spec["past"] + len(tokens))
        x = oracle.weight_rows("token_embd.weight", tokens)
        normalized = oracle.rms(x, "blk.0.attn_norm.weight")
        k = oracle.project(normalized, "blk.0.attn_k").reshape(-1, cfg.kv_heads, cfg.head_dim)
        k = oracle.phase(k, pos)
        data = archives.checked(reference / f"call-{index:02}.npz", archives.CALL_HASHES[index])
        with np.load(io.BytesIO(data)) as archived:
            expected = archived["k0"][-len(tokens):]
            np.testing.assert_allclose(k, expected, atol=3e-5, rtol=4e-5)
            error = float(np.max(np.abs(k - expected)))
        source = x.astype("<f4").tobytes()
        (output / f"{label}.f32").write_bytes(source)
        metadata["inputs"][label] = dict(rows=len(tokens), columns=cfg.hidden, past=spec["past"],
                                         source_sha256=sha256(source).hexdigest(), projected_key_max_abs=error,
                                         archive_sha256=archives.CALL_HASHES[index])
    (output / "fixture.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="ascii")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
