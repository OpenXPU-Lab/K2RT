"""Build narrowly bounded source-only replay images without an SDK or device."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import subprocess


def build(zig: Path, output: Path) -> None:
    source = Path(__file__).resolve().parent
    settings = [(c, t, 0) for c, t in product((2, 4, 8), (1024, 8192))] + [(4, 8192, 1)]
    for cores, tile, control in settings:
        suffix = "-sample" if control else ""
        obj = output / f"c{cores}-t{tile}{suffix}.o"
        wasm = obj.with_suffix(".wasm")
        with obj.open("xb") as f:
            subprocess.run([zig, "clang", "-cc1", "-triple", "wasm32-unknown-unknown",
                "-O2", "-ffp-contract=off", "-fno-builtin", "-std=c++17",
                "-emit-obj", "-x", "c++", f"-DREADBAND_CORES={cores}", f"-DREADBAND_TILE_BYTES={tile}",
                f"-DREADBAND_SAMPLE_CONTROL={control}",
                source / "row_sum_wasm.cpp", "-o", "-"], stdout=f, check=True)
        with wasm.open("xb") as f:
            subprocess.run([zig, "wasm-ld", "--no-entry", "--export=run", "--export=output_moves",
                "--export=sample_control", "--export-memory", str(obj), "-o", "-"], stdout=f, check=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("zig", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    build(args.zig, args.out)
