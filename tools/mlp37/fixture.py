# SPDX-License-Identifier: Apache-2.0
"""Build a local Q4_0 input manifest or verify an independently pinned precision run."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from examples.hpc import replay37 as ledger
from tools.mlp37 import replay as ref


def encoded(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def inputs(raw, names):
    files = {"x.bin": dict(ref.describe(raw["x"]), M=1, K=ref.H, dtype="FP32LE")}
    for role, name in zip(("g", "u", "d"), names, strict=True):
        n, k = (ref.H, ref.I) if role == "d" else (ref.I, ref.H)
        files[role + ".bin"] = dict(ref.describe(raw[role]), tensor=name, N=n, K=k,
                                    dtype="GGUF Q4_0 (18 B/K32)")
    return {"schema": "k2rt.real-mlp37-inputs.v1", "files": files}


def qualify(args, raw):
    root = args.precision
    manifest = (args.inputs / "manifest.json").read_bytes()
    ref.require(sha256(manifest).hexdigest() == args.manifest_sha, "input manifest changed")
    for name, data in raw.items():
        row = json.loads(manifest)["files"][name + ".bin"]
        ref.require(all(row[k] == v for k, v in ref.describe(data).items()), "input hash changed")
    stages, packed, _, _ = ref.compute(raw)
    y = sha256(stages["y"]).hexdigest()
    ledger.check_receipt(root, args.report_sha, args.manifest_sha, y, args.pd, "precision")
    report = ledger.w.decode(ledger.w.read(root / "report.json", args.report_sha))
    ref.require(report["packed_weights_sha256"] == {k: v["sha256"] for k, v in packed.items()},
                "resident panels differ from reference")
    objects = root / "objects"
    observed = ref.body(objects / "z.bin", ref.I * 4)
    ref.require(observed == stages["z"], "SiLU output differs")
    replay, _, _, _ = ref.compute(raw, observed)
    poison = dict(zip(ref.PEAK_LENGTHS, (0x7FC03701, 0x7FC03702, 0x7FC0370B, 0x7FC0370C), strict=True))
    checks, passed = ref.compare_objects(objects, replay, poison)
    ref.require(passed and len(checks) == 17, "precision rejection")
    return dict(schema="k2rt.mlp37.numeric.v1", passed=True, pd=args.pd, buffers=checks,
                precision_report_sha256=args.report_sha, manifest_sha256=args.manifest_sha)


def main():
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--input-sha", nargs=4, required=True, metavar=("G", "U", "D", "X"))
    p.add_argument("--names", nargs=3, metavar=("G", "U", "D"))
    p.add_argument("--precision", type=Path)
    p.add_argument("--manifest-sha")
    p.add_argument("--report-sha")
    p.add_argument("--pd", type=int, choices=(0, 1))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = ref.load_inputs(args.inputs, args.input_sha)
    if args.names:
        if any(x is not None for x in (args.precision, args.manifest_sha, args.report_sha, args.pd)):
            p.error("manifest creation takes no device evidence")
        doc = inputs(raw, args.names)
        expected = ref.compute(raw)[0]["y"]
        print("expected-y-sha", sha256(expected).hexdigest())
    else:
        if not all((args.precision, args.manifest_sha, args.report_sha)) or args.pd is None:
            p.error("provide --names or the full precision evidence")
        doc = qualify(args, raw)
    payload = encoded(doc)
    with args.out.open("xb") as stream:
        stream.write(payload)
    print("sha256", sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
