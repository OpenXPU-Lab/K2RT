"""Stage the fixed SDK fixture without the checkpoint or any mock binaries."""
from pathlib import Path
import hashlib
import shutil
import sys

src = Path(__file__).resolve().parents[2]
resident, upstream, dest = map(Path,sys.argv[1:4])
if sys.argv[4:] not in ([],["--routes"]):
    raise ValueError("expected RESIDENT UPSTREAM NEW_FOLDER [--routes]")
dest.mkdir(parents=True)
for fname in ("libk2rt_tensor.so","libk2rt.so","k2rt-tensor-worker"):
    raw = (resident/fname).read_bytes()
    if b"MOCK free" in raw or (fname=="k2rt-tensor-worker" and b"libxpurt.so" not in raw):
        raise ValueError(fname)
    shutil.copyfile(resident/fname,dest/fname)
for rel in ("compiler/platform/run_graph.py","compiler/platform/lower.py","compiler/platform/resident.py",
            "compiler/platform/verify.py","examples/torch_mlp/run.py",
            "frameworks/torch/check.py","frameworks/torch/check_resident.py"):
    (dest/rel).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src/rel,dest/rel)
if sys.argv[4:]:
    for name in ("run_routes.py","routes.py","verify_routes.py","portfolio_routes.py",
                 "run_workloads17.py","torch_resident.py","verify_workloads17.py","fw17_locks.py",
                 "run_joint17.py","joint17.py","verify_joint17.py",
                 "run_crossover17.py","crossover17.py","verify_crossover17.py"):
        shutil.copyfile(src/"compiler/platform"/name,dest/"compiler/platform"/name)
    shutil.copyfile(src/"compiler/portfolio.py",dest/"compiler/portfolio.py")
    (dest/"runtime/scheduler").mkdir(parents=True)
    shutil.copyfile(src/"runtime/scheduler/resident_queue.py",dest/"runtime/scheduler/resident_queue.py")
    shutil.copyfile(src/"compiler/platform/routes_window.sh",dest/"window.sh")
else:
    shutil.copyfile(src/"compiler/platform/window.sh",dest/"window.sh")
(dest/"upstream").mkdir()
for name in ("feed_forward.py","LICENSE"):
    shutil.copyfile(upstream/name,dest/"upstream"/name)
rows = [hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(dest).as_posix()+"\n"
        for p in sorted(dest.rglob("*")) if p.is_file()]
manifest = "".join(rows).encode()
(dest/"SHA256SUMS").write_bytes(manifest)
print(hashlib.sha256(manifest).hexdigest()," SHA256SUMS")
