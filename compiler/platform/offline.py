"""Run only the isolated CPU mock worker in an offline Docker container."""
import os
import subprocess
from pathlib import Path
import sys

src = Path(__file__).resolve().parents[2]
root = src.parent
name = sys.argv[1]
if not name.isalnum():
    raise ValueError("new alphanumeric run name required")
out = root/"evidence/compiler"/name
args = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:exec,size=2g",
        "--shm-size=512m", "-e", "PYTHONPATH=/torch", "-e", "OMP_NUM_THREADS=1",
        "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1"]
mock_key = "K2RT_PLATFORM_REPLICA_MOCK" if sys.argv[2:] == ["--replicas"] else "K2RT_PLATFORM_MOCK"
inputs = (("K2RT_OFFLINE_TORCH", "/torch"), ("K2RT_OFFLINE_MODEL", "/model"),
          ("K2RT_OFFLINE_UPSTREAM", "/upstream"), (mock_key, "/mock"))
mounts = [(src, "/src"), (out, "/out")]
mounts.extend((Path(os.environ[key]).resolve(strict=True), dest) for key, dest in inputs)
for p, dest in mounts:
    args += ["--mount", f"type=bind,src={p},dst={dest}" + ("" if dest == "/out" else ",readonly")]
args += ["-w", "/src/compiler/platform", "sha256:7069e6530d30257add1d1ebf91f51e35935da96101729eaa550aeec7fa09bdea",
         "python3", "-Bu", "run_graph.py", "/mock", "/model", "/upstream", "/out", "--offline"]
if sys.argv[2:] == ["--routes"]:
    args = args[:args.index("python3")] + ["bash","-ec", """
python3 -Bu run_routes.py /mock /model /upstream /out --offline --collect
python3 -B verify_routes.py /out > /out/verified.json
hash=$(sha256sum /out/profile.json | cut -d' ' -f1)
python3 -Bu run_routes.py /mock /model /upstream /out/replay --offline --profile /out/profile.json --sha256 "$hash"
cmp /out/a0r3.f32 /out/replay/a0r3.f32
python3 -Bu portfolio_routes.py execute /mock /model /upstream /out/portfolio --offline --profile /out/profile.json --sha256 "$hash"
cmp /out/a0r3.f32 /out/portfolio/a0r3.f32
"""]
elif sys.argv[2:] == ["--replicas"]:
    args = args[:args.index("python3")] + ["bash","-ec", """
python3 -Bu run_replicas.py /mock /model /upstream /out --mock
python3 -B verify_replicas.py /out > /out/verified.json
"""]
out.mkdir(parents=True)
with (out/"log").open("wb") as f:
    rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT).returncode
print((out/"log").read_text(errors="replace")[-2600:])
raise SystemExit(rc)
