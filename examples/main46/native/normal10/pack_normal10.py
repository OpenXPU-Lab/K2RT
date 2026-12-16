# SPDX-License-Identifier: Apache-2.0
"""Build the Dense14 normal10 weight supplement for MAIN46 GDN."""
import argparse
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROLES = {"input": ("qkvz", (2048, 12288), "r4fw", "r4fm_normal10"),
         "output": ("out", (4096, 2048), "r4bw", "r4bm_normal10")}
COUNTS = {"input": 14, "output": 16}


def need(value, message):
    if not value:
        raise ValueError(message)


def pin(data):
    return sha256(data).hexdigest()


def load(path):
    data = path.read_bytes()
    return json.loads(data), pin(data)


def contract(index_path, base_path, evidence_path):
    source, source_sha = load(index_path)
    base, base_sha = load(base_path)
    evidence, evidence_sha = load(evidence_path)
    need(source["schema"] == "k2rt.main46.gdn.source-weights.v1"
         and base["schema"] == "k2rt.main46.gdn.packed-weights.v1"
         and base["source_index_sha256"] == source_sha, "base/source binding")
    base_layers = {row["layer"]: row for row in base["layers"]}
    layers = source["layers"]
    matrices = {row["role"]: row for row in evidence["matrices"]}
    need(len(layers) == len(base_layers) == len(base["layers"]) == 30
         and {row["layer"] for row in layers} == set(base_layers), "layer scope")
    need(len(matrices) == len(evidence["matrices"]) == 30, "matrix scope")
    manifest = dict(schema="k2rt.main46.gdn.normal10-weights.v1",
                    source_index_sha256=source_sha, base_manifest_sha256=base_sha,
                    evidence_sha256=evidence_sha, layers=[])
    counts = dict.fromkeys(ROLES, 0)
    plan = []
    for row in sorted(layers, key=lambda item: item["layer"]):
        lid = row["layer"]
        need(type(lid) is int and 0 <= lid < 40, "layer number")
        baseline = base_layers[lid]
        formats = [row[side]["format"] for side in ROLES]
        need(baseline["formats"] == formats, f"L{lid:02d} formats")
        planes = {}
        manifest["layers"].append(dict(layer=lid, formats=formats, planes=planes))
        for side, (name, shape, weights, metadata) in ROLES.items():
            tensor = row[side]
            key = f"{name}-l{lid:02d}"
            need(baseline["source"][side] == dict(bytes=tensor["size"], sha256=tensor["sha256"]),
                 f"{key} base source")
            if tensor["format"] != "Q5_K":
                continue
            proof = matrices.pop(key)
            k, n = shape
            size = k*n//256*176
            need(tuple(tensor["shape"]) == shape and tensor["size"] == size
                 and 0 <= tensor["offset"] <= source["model_bytes"] - size
                 and proof["raw"] == tensor["sha256"], f"{key} Dense14 source")
            planes[weights] = dict(bytes=k*n, sha256=proof["digits"])
            planes[metadata] = dict(bytes=k*n//256*36, sha256=proof["normal10"])
            plan.append((lid, key, tensor, proof, shape, weights, metadata))
            counts[side] += 1
    need(not matrices and counts == COUNTS, "Q5_K coverage")
    return source, manifest, plan


def library(path):
    lib = c.CDLL(str(path.resolve()))
    for name, count in (("pack_q5k_radix4", 3), ("unpack_q5k_radix4", 3),
                        ("meta_to_normal10", 1), ("meta_from_normal10", 1)):
        fn = getattr(lib, "k2rt46b_" + name)
        fn.argtypes = [c.c_uint32, c.c_uint32] + [c.c_void_p, c.c_size_t]*count
        fn.restype = c.c_int
    return lib


def convert(lib, shape, raw, proof, key):
    k, n = shape
    weights = c.create_string_buffer(k*n)
    meta = c.create_string_buffer(k*n//256*36)
    restored = c.create_string_buffer(len(raw))
    need(lib.k2rt46b_pack_q5k_radix4(k, n, raw, len(raw), weights, len(weights),
                                    meta, len(meta)) == 0, f"{key} pack")
    need(pin(weights) == proof["digits"] and pin(meta) == proof["original"], f"{key} radix4 SHA")
    need(lib.k2rt46b_meta_to_normal10(k, n, meta, len(meta)) == 0
         and pin(meta) == proof["normal10"], f"{key} normal10 SHA")
    restored_meta = c.create_string_buffer(len(meta))
    c.memmove(restored_meta, meta, len(meta))
    need(lib.k2rt46b_meta_from_normal10(k, n, restored_meta, len(meta)) == 0
         and pin(restored_meta) == proof["original"]
         and lib.k2rt46b_unpack_q5k_radix4(k, n, weights, len(weights), restored_meta,
                                         len(meta), restored, len(raw)) == 0
         and restored.raw == raw, f"{key} lossless roundtrip")
    return weights, meta


def emit(staging, plan, lib, read):
    for lid, key, tensor, proof, shape, weight_name, meta_name in plan:
        raw = read(key, tensor)
        need(len(raw) == tensor["size"] and pin(raw) == proof["raw"], f"{key} raw SHA")
        weights, metadata = convert(lib, shape, raw, proof, key)
        folder = staging / f"l{lid:02d}"
        folder.mkdir(exist_ok=True)
        for name, region in ((weight_name, weights), (meta_name, metadata)):
            with (folder / (name + ".bin")).open("xb") as out:
                need(out.write(region) == len(region), f"{key} short write")
        print(f"{key} verified", flush=True)


def identity(stream):
    s = os.fstat(stream.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", type=Path, default=HERE/"../weights/source-index.json")
    parser.add_argument("--base-manifest", required=True, type=Path)
    parser.add_argument("--evidence", type=Path, default=HERE/"../../operators/w13_radix4/evidence.json")
    parser.add_argument("--contract-only", action="store_true")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--model", type=Path)
    inputs.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    source, manifest, plan = contract(args.source_index, args.base_manifest, args.evidence)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    if args.contract_only:
        print(manifest_bytes.decode(), end="")
        return
    if args.output is None or args.library is None or (args.model is None and args.raw_dir is None):
        parser.error("packing requires --output, --library, and --model or --raw-dir")
    output = args.output.absolute()
    need(not output.exists() and not output.is_symlink(), "output already exists")
    lib = library(args.library)
    with TemporaryDirectory(prefix=".normal10-", dir=output.parent) as pending:
        staging = Path(pending)/"layers"
        staging.mkdir()
        if args.model is not None:
            with args.model.open("rb") as stream:
                start = identity(stream)
                need(start[2] == source["model_bytes"] and stream.read(4) == b"GGUF", "GGUF identity")

                def read_tensor(key, tensor):
                    stream.seek(tensor["offset"])
                    return stream.read(tensor["size"])

                emit(staging, plan, lib, read_tensor)
                need(identity(stream) == start, "GGUF changed during packing")
        else:
            def read_original(key, tensor):
                with (args.raw_dir/key/"raw.q5_k").open("rb") as stream:
                    need(identity(stream)[2] == tensor["size"], f"{key} raw size")
                    return stream.read(tensor["size"])

            emit(staging, plan, lib, read_original)
        (staging/"manifest.json").write_bytes(manifest_bytes)
        need(not output.exists() and not output.is_symlink(), "output already exists")
        staging.rename(output)
    print(f"{pin(manifest_bytes)}  manifest.json")


if __name__ == "__main__":
    main()
