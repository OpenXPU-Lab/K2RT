"""Build the generated query tile with a bounded freestanding host transport."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

from query_tile import source


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("zig", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "query_tile.xpu").write_bytes(source())
    obj = args.out / "query-tile-host.o"
    wasm = args.out / "query-tile-host.wasm"
    harness = Path(__file__).resolve().with_name("query_tile_wasm.cpp")
    with obj.open("xb") as f:
        subprocess.run([args.zig, "clang", "-cc1", "-triple", "wasm32-unknown-unknown",
            "-O2", "-ffp-contract=off", "-fno-builtin", "-std=c++17",
            "-emit-obj", "-x", "c++", "-I", args.out, harness, "-o", "-"], stdout=f, check=True)
    with wasm.open("xb") as f:
        subprocess.run([args.zig, "wasm-ld", "--no-entry", "--export=run", "--export=count",
            "--export-memory", obj, "-o", "-"], stdout=f, check=True)
