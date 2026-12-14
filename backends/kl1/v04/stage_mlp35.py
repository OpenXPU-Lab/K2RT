# SPDX-License-Identifier: Apache-2.0
"""Stage a separate 17-argument SDNN and CL provider from the public sources."""

from argparse import ArgumentParser
from pathlib import Path

from examples.reuse13.q414_private_abi import PUBLIC, private_abi, replace


ABI = "K2RT_MLP35_1.0"
BACKEND = "backends/kl1/v04/"


def sources(repository: Path = PUBLIC) -> dict[str, bytes]:
    files = private_abi(repository)
    prefix = "src/" + BACKEND
    files[prefix + "aperture_probe.c"] = (repository / BACKEND / "aperture_probe.c").read_bytes()
    files[prefix + "provider.c"] += b"""

#if !defined(K2RT_ENABLE_SDNN_BIND) || defined(K2RT_ENABLE_TIER9)
#error MLP35 requires SDNN and the base allocator
#endif
_Static_assert(K2RT_V04_ARGS == 17, "MLP35 argument count");
_Static_assert(sizeof(k2rt_v04_graph_command) == 600, "MLP35 graph command size");

uint32_t k2rt_v04_mlp35_abi(void) {
    return 0x4D4C5011u;
}
"""

    gate = prefix + "check-sdk.sh"
    files[gate] = replace(files[gate].decode(), "source_file=provider.c",
                          "K2RT_ENABLE_SDNN_BIND=1\nK2RT_ENABLE_TIER9=0\n"
                          "K2RT_ENABLE_PAIR_STUDY=0\nsource_file=aperture_probe.c").encode()

    version = prefix + "exports.map"
    exports = files[version].decode().replace("K2RT_Q414_1.", "K2RT_MLP35_1.")
    exports = replace(exports, "k2rt_study_pair;", "k2rt_v04_mlp35_abi;\n        k2rt_v04_probe_aperture;")
    for unused in ("k2rt_v04_matrix;", "kl1m_pack;", "kl1m_pack3;",
                   "global: k2rt_v04_workspace_budget; k2rt_v04_workspace_alloc;"):
        exports = replace(exports, unused, "")
    files[version] = ("\n".join(line for line in exports.splitlines() if line.strip()) + "\n").encode()
    return files


def stage(destination: Path, *, repository: Path = PUBLIC) -> int:
    destination = destination.resolve()
    if destination.is_relative_to(repository.resolve()):
        raise ValueError("use a fresh staging directory outside the public checkout")
    files = sources(repository)
    destination.mkdir()
    for name, data in files.items():
        output = destination / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    return len(files)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    try:
        count = stage(args.destination)
    except (OSError, ValueError) as error:
        cli.error(str(error))
    print(f"{ABI}: {count} source files in {args.destination.resolve()}")


if __name__ == "__main__":
    main()
