"""Assemble a PrivateUse1 SDK installation. Does not execute a device worker."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def stage_resident_tools(root, stage):
    torch = root / "frameworks/torch"
    for name in ("check.py", "check_resident.py", "qwen_fixture.py",
                 "run_resident.py", "verify_resident.py"):
        stage(torch / name, "frameworks/torch/" + name)
    stage(torch / "resident_window.sh", "window.sh", True)
    # Keep existing SDK commands available without importing the examples tree.
    for name in ("run.py", "verify.py"):
        stage(torch / "mlp_compat.py", "examples/torch_mlp/" + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logical",type=Path,help="logical-card install with the fixed KL1 DSO")
    parser.add_argument("resident",type=Path,help="resident/bin containing the shared Rust library")
    parser.add_argument("upstream",type=Path,help="torchtune v0.6.1 feed_forward.py and LICENSE")
    parser.add_argument("output",type=Path)
    parser.add_argument("--plugin",type=Path,help="prebuilt three-profile plugin, otherwise build it")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)

    def stage(src, name, executable=False):
        target = out/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,target)
        if executable:
            target.chmod(0o755)

    for f in ("libk2rt_tensor.so","libk2rt.so","k2rt-tensor-worker"):
        stage(args.resident/f,f,"worker" in f)
    for f in ("libk2rt-kl1.so","libk2rt_card.so","k2rt-card-worker"):
        stage(args.logical/f,f,"worker" in f)
    for f in ("k2rt-card-worker","k2rt-tensor-worker"):
        code = (out/f).read_bytes()
        if b"K2RT_MOCK_FAIL" in code or b"libxpurt.so" not in code:
            raise ValueError("expected an SDK worker "+f)
    if args.plugin:
        stage(args.plugin,"k2rt_torch.so")
    else:
        subprocess.run([sys.executable,"-B",str(ROOT/"frameworks/torch/build.py"),
                        "--card","--resident",str(out),str(out/"k2rt_torch.so")],check=True)
    code = (out/"k2rt_torch.so").read_bytes()
    for marker in (b"k2rt_tensor_get_api",b"k2rt_card_get_api",b"k2rt_kl1_open_buffers"):
        if marker not in code:
            raise ValueError("incomplete plugin "+repr(marker))
    stage_resident_tools(ROOT, stage)
    for name,sha in (("feed_forward.py","a549ca727c6e9230c7947b96156cf6591db6341c0cf1e535e253fb89ca161250"),
                     ("LICENSE","8ef78c2d6e787b103a0548e73ba2cfe68bc469b5b0e6f5e7db649f1312f4f2a6")):
        stage(args.upstream/name,"upstream/"+name)
        if hashlib.sha256((out/"upstream"/name).read_bytes()).hexdigest()!=sha:
            raise ValueError("unexpected torchtune file "+name)
    rows = [hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(out).as_posix()+"\n"
            for p in sorted(out.rglob("*"),key=lambda p:p.as_posix().lower()) if p.is_file()]
    (out/"SHA256SUMS").write_bytes("".join(rows).encode())
    print(hashlib.sha256((out/"SHA256SUMS").read_bytes()).hexdigest()," SHA256SUMS")


if __name__=="__main__":
    main()
