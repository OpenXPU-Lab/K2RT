#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Export twice and exercise the unpacked distribution with no Git or SDK imports.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
bash tools/kl1/source-kit.sh > "$tmp/kit.tgz"
bash tools/kl1/source-kit.sh | cmp "$tmp/kit.tgz" -
gzip -dc "$tmp/kit.tgz" > "$tmp/kit.tar"
test "$(git get-tar-commit-id < "$tmp/kit.tar")" = "$(git rev-parse HEAD)"
cd "$tmp"
py=${PYTHON:-python3}
revision=$(git -C "$root" rev-parse HEAD)
"$py" -IB "$root/tools/kl1/controller.py" manifest "$root" "$revision" --out "$tmp/controller.json"
"$py" -IB - <<'PY'
import tarfile
import posixpath
import re
from pathlib import PurePosixPath

seen = set()
links = []
with tarfile.open("kit.tgz") as src:
    for item in src:
        p = PurePosixPath(item.name)
        if p.parts[:5] == ("K2RT", "runtime", "kv_cache", "kl1", "queue"):
            raise ValueError(f"retired Stack QKV implementation in distribution: {item.name}")
        if (not p.parts or p.parts[0] != "K2RT" or ".." in p.parts or "\\" in item.name
                or any(x in {".git", "examples", "target", "__pycache__"} for x in p.parts)
                or p.as_posix().casefold() in seen or not (item.isfile() or item.isdir())):
            raise ValueError(item.name)
        seen.add(p.as_posix().casefold())
        if item.isfile():
            magic = src.extractfile(item).read(4)
            if (magic in (b"\x7fELF", b"GGUF", b"PK\x03\x04") or magic.startswith(b"MZ")
                    or p.suffix.lower() in {".so",".bin",".o",".a",".gguf",".dll",".exe",".pyc"}):
                raise ValueError(item.name)
            if p.suffix == ".md":
                text = src.extractfile(item).read().decode("utf-8")
                for link in re.findall(r"\]\(([^)\s]+)\)", text):
                    if ":" not in link and not link.startswith("#"):
                        target = posixpath.normpath(str(p.parent / link.split("#", 1)[0]))
                        links.append((item.name, target))
    paths = set(src.getnames())
    broken = [(origin, target) for origin, target in links if target not in paths]
    if broken:
        raise ValueError(f"{len(broken)} missing documentation targets, first {broken[0]}")
PY
tar -xf kit.tar
cd K2RT
"$py" -IB tools/kl1/controller.py manifest . "$revision" | cmp "$tmp/controller.json" -
for text in LICENSE NOTICE THIRD_PARTY_NOTICES.md frameworks/ggml/kl1/project/LICENSE.llama \
    runtime/dense_q4/group56/public/LICENSE.kunlun native/kl1/iq/THIRD_PARTY_NOTICES.md; do
    test -s "$text"
done
sha256sum --strict -c - <<'LICENSES'
94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d  runtime/strata/licenses/llama.cpp-MIT.txt
949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0  runtime/strata/licenses/Strata-MIT.txt
LICENSES
unset PYTHONPATH
"$py" -IB - <<'RANK'
import csv
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

check = runpy.run_path("tools/admission/allgather64.py")["check_rank"]
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "stderr.log").write_text(
        "K2RT_RANK pd=1 pid=42 generation=1 input=0x1000 output=0x1100 "
        "alloc=2 free=2 H2D=192 D2H=192 upload_waits=2 consumed=1 release=0\n"
    )
    body = [("create", 0, 9, 0, 0), ("alloc", 0, 64, 4096, 0), ("alloc", 0, 128, 4352, 0)]
    for size, address in ((64, 4096), (128, 4352)):
        body.extend([("H2D", 0, size, address, 0), ("wait", 0, 0, 0, 0), ("D2H", 0, size, address, 0)])
    body.extend([("free", 0, 4352, 0, 0), ("free", 0, 4096, 0, 0), ("destroy", 0, 9, 0, 0)])

    def write_trace(prefix):
        with (root / "xre.csv").open("w", newline="") as handle:
            csv.writer(handle).writerows([("op", "rc", "a", "b", "c"), *prefix, *body])

    def reject(mapped):
        try:
            check(root, 1, 42, mapped=mapped)
        except ValueError:
            return
        raise AssertionError("accepted invalid rank trace")

    write_trace([("device", 0, 1, 0, 0)])
    assert "sdk_slot" not in check(root, 1, 42)
    reject(True)
    mapping = [
        ("count", 0, 1, 0, 0), ("list", 0, 0, 0, 0), ("ordinal", 0, 0, 1, 0),
        ("device", 0, 0, 0, 0), ("attr", 0, 0, 0, 256), ("attr", 0, 0, 4, 0),
        ("attr", 0, 0, 1, 1), ("attr", 0, 0, 3, 1),
    ]
    write_trace(mapping)
    receipt = check(root, 1, 42, mapped=True)
    assert (receipt["pd"], receipt["sdk_slot"]) == (1, 0)
    reject(False)
    write_trace(mapping[:-1])
    reject(True)
RANK
"$py" -IB tools/reproduce_device.py --self-test
"$py" -B models/sd15/import_sources.py --help >/dev/null
"$py" -B models/sd15/w53_source.py --help >/dev/null
"$py" -B models/sd15/replicas/vendor.py --help >/dev/null
"$py" -B models/sd15/replicas/test_local.py
for script in models/sd15/{build,replicas/build,replicas/check_admission}.sh; do
    bash -n "$script"
done
test -s models/sd15/replicas/README.md
"$py" -IB compiler/check_isolation.py
"$py" -IB quality/tests/standalone.py
"$py" -IB quality/check.py triad --published quality/k2rt_quality/wiki-triad.json 8d2d1ea802cc881af9c53acad133618d0ad473a99f45a79ff8e6378b3ad63d94 > /dev/null
"$py" -IB tools/kl1/test_controller.py
"$py" -BS -m unittest discover -s frameworks/ggml/model/tests -p 'test_*.py'
"$py" -BS -m unittest compiler.test_model_package
