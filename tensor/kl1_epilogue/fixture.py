"""Rebuild layer-zero gate/up from the frozen MiniCPM model and call archives."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from examples.kl1_v04 import archives
from examples.model_v02.model import Checkpoint
from examples.model_v02.oracle import Oracle


def main(root, weights, reference):
    with weights.open("rb") as source:
        archives.require(archives.file_hash(source) == archives.WEIGHTS, "full model SHA")
    record = json.loads(archives.checked(reference / "run.json", archives.REFERENCE))
    model = Checkpoint(weights)
    oracle = Oracle(model)
    cfg = oracle.config
    archives.require((cfg.hidden, cfg.intermediate, cfg.heads, cfg.kv_heads, cfg.head_dim) == (2048, 6144, 16, 2, 128),
                     "frozen layer shape")
    out = root / "fixtures"
    out.mkdir()
    ledger = dict(model_sha256=archives.WEIGHTS, reference_sha256=archives.REFERENCE, fixtures={})
    past_cache = None
    for index in (0, 1):
        spec = record["calls"][index]
        archived = reference / f"call-{index:02}.npz"
        data = archives.checked(archived, archives.CALL_HASHES[index])
        import io
        tokens = np.asarray(spec["inputs"], dtype="i8")
        position = np.arange(spec["past"], spec["past"] + len(tokens))
        x = oracle.weight_rows("token_embd.weight", tokens)
        a = oracle.rms(x, "blk.0.attn_norm.weight")
        q = oracle.phase(oracle.project(a, "blk.0.attn_q").reshape(-1, cfg.heads, cfg.head_dim), position)
        k = oracle.phase(oracle.project(a, "blk.0.attn_k").reshape(-1, cfg.kv_heads, cfg.head_dim), position)
        v = oracle.project(a, "blk.0.attn_v").reshape(-1, cfg.kv_heads, cfg.head_dim)
        if past_cache:
            k = np.vstack((past_cache[0], k))
            v = np.vstack((past_cache[1], v))
        y = x + oracle.project(oracle.attention(q, k, v, position), "blk.0.attn_output")
        z = oracle.rms(y, "blk.0.ffn_norm.weight")
        gate = oracle.project(z, "blk.0.ffn_gate")
        up = oracle.project(z, "blk.0.ffn_up")
        expected = y + oracle.project(gate * (0.5 + 0.5 * np.tanh(gate * 0.5)) * up, "blk.0.ffn_down")
        with np.load(io.BytesIO(data)) as prior:
            np.testing.assert_allclose(k, prior["k0"], atol=3e-5, rtol=4e-5)
            np.testing.assert_allclose(v, prior["v0"], atol=3e-5, rtol=4e-5)
            np.testing.assert_allclose(expected, prior["layers"][0], atol=3e-5, rtol=4e-5)
            prior_error = float(np.max(np.abs(expected - prior["layers"][0])))
            past_cache = prior["k0"], prior["v0"]
        label = spec["phase"]
        files = {}
        for name, tensor in (("gate", gate), ("up", up)):
            payload = tensor.astype("<f4").tobytes()
            (out / f"{label}-{name}.f32").write_bytes(payload)
            files[name] = sha256(payload).hexdigest()
        ledger["fixtures"][label] = dict(rows=len(tokens), columns=cfg.intermediate, past=spec["past"],
                                         archive_sha256=archives.CALL_HASHES[index], sha256=files,
                                         full_layer_max_abs=prior_error)
    (out / "fixture.json").write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="ascii")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
