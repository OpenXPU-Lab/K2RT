"""Build exact long prompts with the existing Strata renderer and tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measure", type=Path, required=True, help="pinned MAIN42 measure41.py")
    ap.add_argument("--tokenizer", type=Path, required=True, help="matching local tokenizer export")
    ap.add_argument("--frontend", nargs="+", type=Path, required=True, help="pinned Strata terminal and optional dependencies")
    ap.add_argument("--target", type=int, nargs="+", choices=(2048, 4032), required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if len(set(args.target)) != len(args.target):
        ap.error("duplicate rung")
    source = runpy.run_path(str(args.measure))
    encode = source["strata_encoder"](args.tokenizer, args.frontend)
    fixtures = ROOT / "fixtures"
    pinned = {path.stem: json.loads(path.read_bytes()) for path in fixtures.glob("ctx*.json")}
    model = pinned["ctx128-cold"]["request"]["model"]
    opts = dict(ladder_targets=[128, 512], ladder_max_new=32, prefix_reuse_enabled=False)
    for name, req, goal, ids in source["ladder_cases"](model, opts, encode):
        historical = pinned[name]
        if req != historical["request"] or len(ids) != historical["goal"]["prompt_target"]:
            raise ValueError(f"{name}: local tokenizer or renderer does not match the historical request")
    source["LADDER_ANSWERS"][4032] = source["LADDER_ANSWERS"][4096]
    opts["ladder_targets"] = args.target
    records = source["ladder_cases"](model, opts, encode)
    args.output.mkdir()
    for name, request, goal, ids in records:
        encoded = json.dumps(ids, separators=(",", ":")).encode()
        record = dict(request=request, goal=goal, rendered_ids_sha256=hashlib.sha256(encoded).hexdigest())
        (args.output / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
        print(name, len(ids), goal["shared_prefix_tokens"], record["rendered_ids_sha256"])


if __name__ == "__main__":
    main()
