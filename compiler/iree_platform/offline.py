"""Build IREE from frozen sources, then test the HAL only against mock workers."""
from pathlib import Path
import os
import subprocess
import sys

src = Path(__file__).resolve().parents[2]
root = src.parent
evidence = root/"evidence/iree_platform"
name = sys.argv[1]
if not name.isalnum():
    raise ValueError("new alphanumeric run name required")
out = evidence/name
args = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:exec,size=3g",
        "--shm-size=512m", "-e", "PYTHONPATH=/torch", "-e", "OMP_NUM_THREADS=1",
        "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1"]
mounts = [(src, "/src"),(out, "/out")]
if name=="runtime":
    inputs = (("K2RT_IREE_FROZEN", "/frozen"),)
    command = "bash ../iree_fleet/runtime.sh /frozen /tmp/iree && tar -C /tmp -czf /out/runtime.tgz iree && sha256sum /out/runtime.tgz"
else:
    inputs = (("K2RT_OFFLINE_TORCH", "/torch"), ("K2RT_OFFLINE_MODEL", "/model"),
              ("K2RT_OFFLINE_UPSTREAM", "/upstream"), ("K2RT_IREE_PLAN", "/plan.json"),
              ("K2RT_PLATFORM_MOCK", "/mock"))
    mounts.append(((evidence/"runtime/runtime.tgz").resolve(strict=True), "/runtime.tgz"))
    command = "bash build.sh"
mounts.extend((Path(os.environ[key]).resolve(strict=True), dest) for key, dest in inputs)
for p, dest in mounts:
    args += ["--mount", f"type=bind,src={p},dst={dest}" + ("" if dest == "/out" else ",readonly")]
args += ["-w", "/src/compiler/iree_platform", "sha256:7069e6530d30257add1d1ebf91f51e35935da96101729eaa550aeec7fa09bdea",
         "bash","-ec",command]
out.mkdir(parents=True)
with (out/"log").open("wb") as f:
    rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT).returncode
print((out/"log").read_text(errors="replace")[-2600:])
raise SystemExit(rc)
