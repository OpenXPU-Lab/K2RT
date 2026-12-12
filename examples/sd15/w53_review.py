"""Audit W53 asset identities and historical same-seed application outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ASSETS_SHA = "2fa45c4e31c5e2e0db09e2d271ed88bb81cc36123fe3c234165b2a7f89c5e8a7"
VARIABLES = {
    "SD15_RESIDENT_BIN": "resident", "SD15_W25_BIN": "pipeout", "SD15_FULLPV_BIN": "fullhead51q",
    "SD15_CROSS_BIN": "batched47", "SD15_GEGLU_BIN": "natural",
}
INPUTS = ("context.bin", "time.bin", "schedule.tsv", "init_f32.bin")
OUTPUTS = (*(f"step{i:02d}.bin" for i in range(1, 21)), "device-output.bin", "k200.png")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def output_request(out, name):
    prepare = read(out / "light.json")
    pipeline = read(out / "pipeline.json")
    values = {file: digest(out / file) for file in (*INPUTS, *OUTPUTS)}
    require(prepare["seed"] == 20261109 and prepare["cfg"] == 7.5 and prepare["steps"] == 20,
            "unexpected request seed, CFG or step count")
    require(prepare["hashes"] == pipeline["inputs_sha256"] ==
            {key: values[key] for key in INPUTS}, "input identity mismatch " + name)
    require(all((out / f"step{i:02d}.bin").stat().st_size == 65536 for i in range(1, 21)) and
            (out / "device-output.bin").stat().st_size == 3 * 512 * 512 * 4 and
            (out / "k200.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "output extent " + name)
    log = (out / "device.log").read_text()
    count = re.findall(r"native_softmax_calls=(\d+) fused_qk_calls=(\d+) fullpv_calls=(\d+) "
                       r"cross_calls=(\d+) geglu_calls=(\d+) im2col_conv_calls=(\d+)", log)
    trajectory, = re.findall(r"^trajectory_ms=([0-9.]+)", log, re.M)
    require(count == [("0", "0", "1440", "640", "320", "520")], "unexpected W53 graph counts")
    arena = re.search(r"^k2rt_scratch (.+)$", log, re.M)
    return dict(request={k: prepare[k] for k in ("prompts", "seed", "steps", "cfg", "token_ids")},
                artifact_sha256=values, process_to_png_s=pipeline["process_to_png_s"],
                trajectory_ms=float(trajectory),
                legacy_ops=dict(resident_softmax=0, reverse_qk=0, fullpv=1440, crosspv=640, geglu=320),
                k2rt_scratch=dict(re.findall(r"(\w+)=(\d+)", arena[1])) if arena else None)


def request(device, name):
    return output_request(device / name / "outputs", name)


def provider_output(out, host_euler):
    result = output_request(out, "admitted W53")
    cases = read(HERE.parents[1]/"docs/research/sd14.json")["cases"]
    rows = [row["outputs"] for row in cases if row["profile"]=="w53"]
    require(rows and all(row==result["artifact_sha256"] for row in rows), "W53 fixed request artifacts differ")
    unet, vae = ((out/name).read_text() for name in ("device.log", "vae-device.log"))
    require(re.findall(r"(?m)^SD14_IMAGE_BOUND (\w+)$",unet)==["resident","reverse","full","cross","geglu"] and
            re.findall(r"(?m)^step=(\d+) ",unet)==[str(i) for i in range(1,21)] and
            "SD14_DISPATCH_COMPLETE resident=0 reverse=0 full=1440 cross=640 geglu=320" in unet,
            "W53 admitted dispatch inventory")
    for worker,log in (("unet",unet),("vae",vae)):
        require(f"SD14_OWNER_ENTER {worker} pd=0 pci=256" in log and f"SD14_OWNER_EXIT {worker}" in log and
                re.search(r"(?m)^k2rt_scratch .*\blive=0 retired=0$",log), "W53 owner completion: " + worker)
    points = re.findall(r"\bpointwise_submits=(\d+)\b",unet)
    require(points==([] if host_euler else ["300"]), "W53 Euler route mismatch")
    result["scope"] = "fixed PD0 request, application output and worker completion logs"
    return result


def review(device):
    index = device / "assets.json"
    require(digest(index) == ASSETS_SHA, "unknown historical asset inventory")
    files = read(index)["files"]
    header = (HERE / "w53_images.h").read_text()
    runs = {name: request(device, name)
            for name in ("sd53-image-01", "sdpool-image-01", "sdinstall-image-01")}
    routes = {name: read(device / name / "invocation.json")["env"] for name in runs}
    ledger = {}
    for option, base in VARIABLES.items():
        path = routes["sd53-image-01"][option]
        require(Path(path).name == base and all(run[option] == path for run in routes.values()),
                "asset route differed " + option)
        code, entry = (files[path + suffix] for suffix in (".bin", ".entry"))
        require(f'"{option}",{code["size"]},{entry["size"]},"{code["sha256"]}",' in header and
                f'"{entry["sha256"]}"' in header, "runtime and historical asset identity differ")
        ledger[option] = dict(path=path, code_bytes=code["size"], entry_bytes=entry["size"],
                              code_sha256=code["sha256"], entry_sha256=entry["sha256"],
                              image_capture="file_identity_only", compiler_provenance=None,
                              admission="rejected")
    reference = runs["sd53-image-01"]
    for name, historical in runs.items():
        require(historical["request"] == reference["request"] and
                historical["artifact_sha256"] == reference["artifact_sha256"],
                "historical same-seed comparison diverged " + name)
    return dict(scope="historical W53 runs, no new device execution", assets=ledger,
                verified_equal_files=len(INPUTS) + len(OUTPUTS), historical=runs,
                new_gate_admission=False, scratch_owner="K2RT native arena",
                vendor_code_weight_and_launch_owner="W53 SDK adapter")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("device", nargs="?", type=Path)
    cli.add_argument("--provider-output", type=Path)
    cli.add_argument("--host-euler", action="store_true")
    args = cli.parse_args()
    if bool(args.device)==bool(args.provider_output) or (args.host_euler and not args.provider_output):
        cli.error("supply the historical evidence directory or --provider-output")
    try:
        result = provider_output(args.provider_output,args.host_euler) if args.provider_output else review(args.device)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.exit(2, f"REJECT: {exc}\n")
    print(json.dumps(result, indent=2))
