"""Run the subgraph suite with the pinned cached CPU IREE toolchain container."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess


SRC = Path(__file__).resolve().parents[2]
IMAGE = "sha256:7069e6530d30257add1d1ebf91f51e35935da96101729eaa550aeec7fa09bdea"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-owner", action="store_true", help="build the Rust CPU owner from source with cached toolchains")
    mode.add_argument("--norms", action="store_true", help="run the separately captured softmax and RMSNorm replay")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True)
    command = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=2g",
               "--mount", f"type=bind,src={SRC},dst=/src,readonly",
               "--mount", f"type=bind,src={output},dst=/out", "--workdir", "/src"]
    prepare, owner = "", ""
    if args.with_owner:
        rust = Path(os.environ["K2RT_RUST_CACHE"]).resolve(strict=True)
        cargo = Path(os.environ["K2RT_CARGO_CACHE"]).resolve(strict=True)
        command += ["--mount", f"type=bind,src={rust},dst=/rust,readonly",
                    "--mount", f"type=bind,src={cargo},dst=/cargo,readonly", "-e", "RUST_CACHE=/rust",
                    "-e", "CARGO_CACHE=/cargo", "-e", "CARGO_TARGET_DIR=/tmp/target"]
        prepare = ("source backends/logical_batch/toolchain.sh && "
                   "cargo build --release --locked --offline && ")
        owner = " --cpu-owner-lib /tmp/target/release/libk2rt.so"
    if args.norms and os.environ.get("K2RT_SUBGRAPH_FIXTURES"):
        fixtures = Path(os.environ["K2RT_SUBGRAPH_FIXTURES"]).resolve(strict=True)
        command += ["--mount", f"type=bind,src={fixtures},dst=/fixtures,readonly",
                    "-e", "K2RT_SUBGRAPH_FIXTURES=/fixtures"]
    example = "norms.py" if args.norms else "run.py"
    command += [IMAGE, "bash", "-ec", prepare + "python3 -B examples/subgraphs/test_graph.py && "
                f"python3 -B examples/subgraphs/{example} --out /out --iree" + owner]
    raise SystemExit(subprocess.run(command).returncode)


if __name__ == "__main__":
    main()
