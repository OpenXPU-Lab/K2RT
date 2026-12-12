"""Test the new observer and reference entirely offline on an archived decode row."""

import argparse
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import k2rt_adjacent_capture as capture
from verify_adjacent import HEADER, WIDTH, f32, reference, sha, verify


LABEL = "model.layers.0.self_attn.o_proj"
EXPECTED_INPUT = "3b75e31ef89c64b8f34dfa9cc74e9c39a38a30a0eca867008a3b7a92109cb873"


class FixtureTensor:
    """Minimal tensor interface for testing the observation hook without torch."""

    device = SimpleNamespace(type="cpu")
    dtype = "torch.float16"

    def __init__(self, data, shape):
        self.data, self.shape = data, shape

    def is_contiguous(self):
        return True

    def detach(self):
        return self

    def numpy(self):
        return self

    def tobytes(self, order):
        assert order == "C"
        return self.data

    def data_ptr(self):
        return id(self)


def exercise_observer(root, source, epsilon, row_count=1):
    """Run capture on actual norm payload with a clearly synthetic BIN ABI trace."""
    stage = b"4"
    root.mkdir(mode=0o700)
    (root / "phase").write_bytes(stage)
    trace = root / "events.tsv"
    trace.write_text("\t".join(HEADER) + "\n", encoding="ascii")
    writer = trace.open("a", encoding="ascii", newline="\n")
    seq = 0
    used = 0

    def event(op, idx, other, m, n, k, x, y):
        nonlocal seq, used
        seq += 1
        xs, ys = ("w", "mx") if op == "W" else ("x", "y")
        (root / f"{seq}.{xs}").write_bytes(x)
        (root / f"{seq}.{ys}").write_bytes(y)
        used += len(x) + len(y)
        record = (seq, 0 if op == "W" else int(stage), op, idx, other, m, n, k, 0, 1, sha(x), sha(y), used)
        writer.write("\t".join(str(v) for v in record) + "\n")
        writer.flush()

    for idx, n, k in ((4, 12288, 2048), (5, 2048, 6144), (6, 2560, 2048)):
        event("W", idx, 0, 0, n, k, bytes(n * k), bytes(n * 4))
    m = row_count
    before = source["projection"] * m
    x = FixtureTensor(before, (m, WIDTH))
    residual = FixtureTensor(source["residual-input"] * m, (m, WIDTH))
    gamma = FixtureTensor(source["gamma"], (WIDTH,))
    calls = 0

    def archived_native(hidden, old, weight, eps):
        nonlocal calls
        calls += 1
        assert weight is gamma and eps == epsilon
        hidden.data, old.data = source["norm"] * m, source["reference-residual"] * m

    def forward(hidden, old):
        capture.invoke_fused(archived_native, hidden, old, gamma, epsilon)
        return hidden, old

    with patch.dict(os.environ, {"K2RT_CAPTURE_ADJACENT": "1", "K2RT_CAPTURE_DIR": str(root)}):
        # An earlier call without provider MLP must neither be saved nor use the phase slot.
        assert capture.observe_norm(forward, x, residual) == (x, residual)
        assert not list(root.glob("adjacent-*"))
        x.data = before
        residual.data = source["residual-input"] * m
        event("G", 4, 5, m, 6144, WIDTH, bytes(2 * m * WIDTH), before)
        assert capture.observe_norm(forward, x, residual) == (x, residual)
        event("F", 6, 0, m, 2560, WIDTH, x.data, bytes(2 * m * 2560))
        assert capture.observe_norm(forward, x, residual) == (x, residual) and calls == 3
    writer.close()
    entry = root / f"adjacent-{int(stage)}-m{m}"
    binding = sha(trace.read_bytes())
    result = verify(root, entry, os.getpid(), binding)
    for pid, digest in ((os.getpid() + 1, binding), (os.getpid(), "0" * 64)):
        try:
            verify(root, entry, pid, digest)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid worker or trace identity accepted")
    # Internal manifest digests alone cannot admit a normalized tensor from a different batch.
    norm = entry / "normalized.f16"
    changed = bytes([norm.read_bytes()[0] ^ 1]) + norm.read_bytes()[1:]
    norm.write_bytes(changed)
    manifest_path = entry / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"][norm.name]["sha256"] = sha(changed)
    manifest_path.write_text(json.dumps(manifest), encoding="ascii")
    try:
        verify(root, entry, os.getpid(), binding)
    except ValueError as exc:
        assert "different batch" in str(exc)
    else:
        raise AssertionError("cross-batch normalization accepted")
    return {"rows": m, "exact_residual_words": result["exact_residual_words"],
            "exact_normalized_words": result["exact_normalized_words"], "rejections": 3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("temporary_root", type=Path)
    args = parser.parse_args()
    keys = ("projection", "residual-input", "gamma", "norm", "reference-residual")
    source = {name: (args.fixture / f"{LABEL}.{name}.f16").read_bytes() for name in keys}
    assert all(len(value) == 4096 for value in source.values())
    assert sha(source["projection"]) == EXPECTED_INPUT
    config = args.config.read_bytes()
    model = json.loads(config)
    assert model["_name_or_path"] == "openbmb/MiniCPM5-2B" and model["hidden_size"] == WIDTH
    epsilon = f32(model["rms_norm_eps"])
    residual, norm = reference(source["projection"], source["residual-input"], source["gamma"], epsilon, 1)
    assert residual == source["reference-residual"] and norm == source["norm"]
    changed_residual = struct.pack(f"<{WIDTH}e", *[8.0] * WIDTH)
    local_residual, local_norm = reference(source["projection"] * 8,
        changed_residual * 7 + source["residual-input"], source["gamma"], epsilon, 8)
    assert local_residual[-4096:] == residual and local_norm[-4096:] == norm
    with tempfile.TemporaryDirectory(dir=args.temporary_root) as temporary:
        edge = [exercise_observer(Path(temporary) / f"m{m}", source, epsilon, m) for m in (1, 8)]
    print(json.dumps({"scope": "archived actual MiniCPM O projection -> post-attention RMS; adjacent MLP/QKV hooks use synthetic events",
                      "actual_single_row": {"exact_residual_words": WIDTH, "exact_normalized_words": WIDTH,
                                            "sha256": {name: sha(data) for name, data in source.items()}},
                      "epsilon": {"value": epsilon, "source_config_sha256": sha(config)},
                      "synthetic_observer_controls": edge,
                      "synthetic_batch_companion_control": "changed seven rows, preserved target row's two outputs"}, indent=2))


if __name__ == "__main__":
    main()
