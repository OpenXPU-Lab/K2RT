# SPDX-License-Identifier: Apache-2.0
"""Stage the isolated, versioned ABI used by the reviewed Community Q4 adapter."""

from argparse import ArgumentParser
from pathlib import Path


PUBLIC = Path(__file__).resolve().parents[2]
ABI = "K2RT_Q414_1.0"


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError("private ABI source changed around " + old)
    return text.replace(old, new)


def private_abi(repository=PUBLIC):
    files = {}
    names = ("provider.c", "provider.h", "provider_graph.inc", "provider_resident.inc",
             "provider_cycle.inc", "check-sdk.sh", "build.sh")
    prefix = "backends/kl1/v04/"
    for name in (*[prefix + leaf for leaf in names], "include/k2rt.h", "include/k2rt_buffer.h",
                 "runtime/admission/image_admission.h", "runtime/native.py",
                 "examples/kl1_v04/harness.py", "examples/kl1_v04/native.py"):
        source = repository / name
        files["src/" + name] = source.read_bytes()
    for leaf in ("archived_owner.c", "archived_owner.h", "archived_xre.h", "v03.h"):
        name = "backends/kl1/v03/" + leaf
        files["src/" + name] = (repository / name).read_bytes()
    for name in ("commands.py", "graph7.py"):
        files["src/compiler/v04/" + name] = (repository / "compiler/v04" / name).read_bytes()
    header = "src/" + prefix + "provider.h"
    files[header] = replace(files[header].decode(), "K2RT_V04_ARGS = 16", "K2RT_V04_ARGS = 17").encode()
    impl = "src/" + prefix + "provider.c"
    declaration = "static uint32_t image_words(const k2rt_v04_image *image) {"
    check_size = ('_Static_assert(sizeof(k2rt_v04_image) == 56, "Q414 image ABI");\n'
                  '_Static_assert(sizeof(k2rt_v04_graph_command) == 600, "Q414 graph ABI");\n\n')
    gated = replace(files[impl].decode(), declaration, check_size + declaration)
    old = "if (!aperture(packed[i], a->bytes)) return K2RT_UNSUPPORTED;"
    new = "if ((packed[i] & 255) || !aperture(packed[i], a->bytes)) return K2RT_UNSUPPORTED;"
    files[impl] = replace(gated, old, new).encode()
    export_map = (repository / prefix / "exports.map").read_text(encoding="utf-8")
    files["src/" + prefix + "exports.map"] = export_map.replace("K2RT_V04_1.", "K2RT_Q414_1.").encode()
    python = files["src/runtime/native.py"].decode()
    python = replace(python, "U8 * 16", "U8 * 17", 2)
    python = replace(python, "Arg * 16", "Arg * 17")
    python = replace(python, "class Report(c.Structure):",
                     'if (c.sizeof(Image), c.sizeof(GraphCommand)) != (56, 600):\n'
                     '    raise RuntimeError("Q414 private host ABI size")\n\n\nclass Report(c.Structure):')
    files["src/runtime/native.py"] = python.encode()

    return files


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    destination = args.destination.resolve()
    if destination.is_relative_to(PUBLIC):
        cli.error("use a fresh staging directory outside the public checkout")
    files = private_abi()
    destination.mkdir()
    for name, data in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"{ABI}: {len(files)} source files in {destination}")


if __name__ == "__main__":
    main()
