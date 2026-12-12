#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exec the admitted W53 pipeline inside a caller-controlled device window."""

from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time


ASSETS = Path(__file__).with_name("provider_images.json")
PINS = {
    "checkpoint": "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916",
    "unet weights": "636c4cae7a9a7d77d4fa13f8fec447b8c70628031142f330ba0916f929e67dca",
    "vae weights": "cc9cd1f81d65a012728da08fb0037eb56a59f780b3e4ae913ad9cdc631404ac9",
    "clip header": "63ac7a404fdd2cf2acd7ad226b8a3a0dd5150628a5428bf710f97dec524dc8db",
    "clip context": "bbeccb96a21412d681406d9d8f849ac5728204b94f20002cb3b5042b0d0ff097",
    "xdnn": "a4b161ca8747c9ca6d39c8a4ce631fb6712044234cea5a98d35095eaaf11c90e",
    "xre": "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0",
}
RELEASE = {"libk2rt.so", "libk2rt_native_arena.so", "libk2rt_pointwise.so", "k2rt-sd-unet", "k2rt-sd-vae",
           "pipeline.py", "prepare.py", "tokenizer.json"}
IMAGE_OPTIONS = ("SD15_RESIDENT_BIN", "SD15_W25_BIN", "SD15_FULLPV_BIN", "SD15_CROSS_BIN", "SD15_GEGLU_BIN")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    value = sha256()
    with path.open("rb") as file:
        for data in iter(lambda: file.read(4 << 20), b""):
            value.update(data)
    return value.hexdigest()


def inherited_leases():
    pairs = []
    for index in (1,2):
        fd = int(os.environ[f"SD14_LOCK{index}_FD"])
        path = Path(os.environ[f"SD14_LOCK{index}_PATH"]).resolve(strict=True)
        require(3 <= fd <= 1048576, "W53 invalid supervisor descriptor")
        file = os.fstat(fd)
        require(stat.S_ISREG(file.st_mode) and os.path.samestat(file,path.stat()), "W53 supervisor descriptor identity")
        pairs.append((fd,path))
    require(pairs[0][0] != pairs[1][0] and not pairs[0][1].samefile(pairs[1][1]), "W53 supervisor leases must be distinct")
    for fd,_ in pairs:
        fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    return pairs


def verify_release(app):
    pins = {}
    for line in (app/"SHA256SUMS").read_text("ascii").splitlines():
        value, name = line.split()
        require(name in RELEASE and name not in pins and re.fullmatch("[0-9a-f]{64}",value), "W53 release manifest")
        pins[name] = value
    require(set(pins) == RELEASE, "W53 release inventory")
    for name,value in pins.items():
        require(digest(app/name)==value, "W53 release integrity: " + name)


def verify_linkage(app, xdnn, xre, env):
    for worker in ("k2rt-sd-unet", "k2rt-sd-vae"):
        proc = subprocess.run(["ldd","-r",str(app/worker)],env=env,capture_output=True,text=True,check=True,timeout=20)
        text = proc.stdout + proc.stderr
        require("not found" not in text and "undefined symbol" not in text, "W53 unresolved runtime ABI")
        paths = dict(re.findall(r"(?m)^\s*(\S+) => (.+?)\s+\(0x[0-9a-f]+\)\s*$",text))
        expected = dict(zip(("libk2rt.so","libk2rt_native_arena.so","libxpuapi.so","libxpurt.so.1"),
                            (app/"libk2rt.so",app/"libk2rt_native_arena.so",xdnn,xre),strict=True))
        if "libk2rt_pointwise.so" in paths:
            expected["libk2rt_pointwise.so"] = app/"libk2rt_pointwise.so"
        require(all(name in paths and Path(paths[name]).samefile(file) for name,file in expected.items()),
                "W53 wrong runtime library")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    for option in ("checkpoint","unet-reference","vae-reference","clip-reference","xdnn-libdir","xre-libdir"):
        parser.add_argument("--"+option,type=Path,required=True)
    args = parser.parse_args()
    pairs = inherited_leases()
    build = args.build.resolve(strict=True)
    app = build/"release"
    verify_release(app)
    checkpoint, unet, vae, clip = [value.resolve(strict=True) for value in
                                    (args.checkpoint,args.unet_reference,args.vae_reference,args.clip_reference)]
    xdnn = args.xdnn_libdir.resolve(strict=True)/"libxpuapi.so"
    xre = args.xre_libdir.resolve(strict=True)/"libxpurt.so.1"
    assets = (checkpoint,unet/"weights.tsv",vae/"weights.tsv",clip/"prepare.json",clip/"context.bin",xdnn,xre)
    for (name,pin),file in zip(PINS.items(),assets,strict=True):
        require(digest(file)==pin, "W53 external fixture integrity: " + name)

    env = dict(PATH="/usr/local/bin:/usr/bin:/bin",HOME=str(Path.home()),LANG="C.UTF-8",LC_ALL="C.UTF-8",
               PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",
               LD_LIBRARY_PATH=os.pathsep.join(map(str,(app,xdnn.parent,xre.parent))),
               SD14_CHECKPOINT=str(checkpoint),SD14_UNET_REFERENCE=str(unet),SD14_VAE_REFERENCE=str(vae),
               SD14_CLIP_REFERENCE=str(clip),SD15_DEFER_WAIT="1",SD15_WEIGHT16="1",SD15_QTILE="1024",SD15_L3_SCORE="1")
    for index,(fd,path) in enumerate(pairs,1):
        env[f"SD14_LOCK{index}_FD"] = str(fd)
        env[f"SD14_LOCK{index}_PATH"] = str(path)
    rows = json.loads(ASSETS.read_bytes())
    require(rows==json.loads((build/"images.json").read_bytes()), "W53 reviewed image metadata")
    for option,row in zip(IMAGE_OPTIONS,rows,strict=True):
        prefix = build/"images"/row["stem"]
        require(all(digest(prefix.with_suffix("."+suffix))==value for suffix,value in row["pins"].items()),
                "W53 image staging integrity")
        env[option] = str(prefix)
    verify_linkage(app,xdnn,xre,env)
    require(Path("/sys/module/kunlun/parameters/kl1_p2p_direct").read_text().strip()=="0", "W53 same-domain driver configuration")
    output = args.output.resolve()
    output.mkdir(mode=0o700)
    for fd,_ in pairs:
        os.set_inheritable(fd,True)
    env["SD15_REQUEST_START_NS"] = str(time.monotonic_ns())
    os.execve(sys.executable,[sys.executable,"-B",str(app/"pipeline.py"),str(output),str(app/"k2rt-sd-unet")],env)


if __name__ == "__main__":
    main()
