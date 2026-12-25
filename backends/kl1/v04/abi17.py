# SPDX-License-Identifier: Apache-2.0
"""Stage the 17-argument ABI or just the verified Native17 link headers."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path


PUBLIC = Path(__file__).resolve().parents[3]
ABI = "K2RT_Q414_1.0"
PROVIDER = "backends/kl1/v04/provider.h"

# Same final bytes as the independent native/kl1/iq/resident/build.sh gate.
RESIDENT_HEADERS = {
    PROVIDER: "6d539e45332f32b03ca9124811bc7bf4b5ea5f212bef16df358ab89071cc113e",
    "include/k2rt.h": "314f3637784a583ef5acb43bfe51decc0a14dcc873ea3992843f757f274f14c5",
    "include/k2rt_buffer.h": "85a68999c31dce1236f2b7d4675acf7983f9a14762f8e47298b8ee6436efc9eb",
}


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError("private ABI source changed around " + old)
    return text.replace(old, new)


def provider_header(text: str) -> str:
    return replace(text, "K2RT_V04_ARGS = 16", "K2RT_V04_ARGS = 17")


def stage_headers(destination: Path, repository: Path = PUBLIC) -> None:
    """Prepare declarations for an already provisioned Native17 library."""
    repository = repository.resolve()
    if destination.resolve().is_relative_to(repository):
        raise ValueError("choose a header directory outside the public checkout")
    files = {}
    for name, expected in RESIDENT_HEADERS.items():
        path = repository / name
        if path.resolve() != path:
            raise ValueError(f"linked header: {name}")
        data = path.read_bytes()
        if name == PROVIDER:
            close = "k2rt_status k2rt_v04_close(k2rt_v04_session**);\n"
            probe = (
                "/* Private monitor: require the exact owned allocation, offset zero. */\n"
                "k2rt_status k2rt_v04_probe_aperture(k2rt_v04_session*, uint32_t pd, uint64_t id,\n"
                "                                   uint64_t bytes, uint64_t *base);\n"
            )
            data = replace(provider_header(data.decode()), close, close + probe).encode()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"unexpected Native17 header: {name}")
        files[name] = data

    destination.mkdir()
    for name, data in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)


def private_abi(repository=PUBLIC):
    files = {}
    names = ("provider.c", "provider.h", "provider_graph.inc", "provider_resident.inc",
             "provider_cycle.inc", "check-sdk.sh", "build.sh")
    prefix = "backends/kl1/v04/"
    for name in (*[prefix + leaf for leaf in names], "include/k2rt.h", "include/k2rt_buffer.h",
                 "runtime/admission/image_admission.h", "runtime/native.py"):
        source = repository / name
        files["src/" + name] = source.read_bytes()
    for leaf in ("archived_owner.c", "archived_owner.h", "archived_xre.h", "v03.h"):
        name = "backends/kl1/v03/" + leaf
        files["src/" + name] = (repository / name).read_bytes()
    # Runtime imports the compatibility facade, which lowers through the
    # canonical IR and Registry. Matrix signatures are imported at bind time.
    for name in ("ir/__init__.py", "ir/commands.py", "registry.py", "portfolio.py",
                 "v04/commands.py", "v04/graph7.py", "v04/matrix.py", "v04/q8_panel.py",
                 "v04/fold.py", "v04/stacked.py", "v04/wide.py"):
        files["src/compiler/" + name] = (repository / "compiler" / name).read_bytes()
    header = "src/" + PROVIDER
    files[header] = provider_header(files[header].decode()).encode()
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


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--headers", type=Path, required=True, metavar="NEW_DIRECTORY")
    args = cli.parse_args()
    try:
        stage_headers(args.headers)
    except (OSError, ValueError) as error:
        cli.error(str(error))
