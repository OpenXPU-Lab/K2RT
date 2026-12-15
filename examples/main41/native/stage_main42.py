#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bind the path-free MAIN42 layer and kernel manifest to a new local plan."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_SHA = "3bc55843daab4875084041f017c34e9d877028d4cda509e354fd6fd2e46a817b"
EXT_SHA = "6dee46c210b861b523c25a81eac443148760f166008bfe60528917cf5d35e0fd"
LAYER_MODE = {3: "iq2s", 28: "iq2s", 37: "xxs"}
EXTRA_BYTES = 31798016

spec = importlib.util.spec_from_file_location("main41_build_plan", HERE / "build_plan.py")
main41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main41)


def approved_json(path, pin):
    raw = path.read_bytes()
    main41.require(sha256(raw).hexdigest() == main41.hex_digest(pin), f"manifest digest: {path.name}")
    return main41.parse(raw)


def select(device_map, layers):
    base = main41.deployment(approved_json(HERE / "deployment/iq3s-layout.json", BASE_SHA), device_map)
    main41.validate(base)
    extra = approved_json(HERE / "deployment/pure-layers42.json", EXT_SHA)
    main41.require(extra["base"] == BASE_SHA and extra["model"] == base["model"] and
                   extra["workspace_bytes"] == EXTRA_BYTES and len(set(layers)) == len(layers) and
                   set(layers) <= LAYER_MODE.keys(), "extension identity or selection")
    extra["layers"] = [entry for entry in extra["layers"] if entry["id"] in layers]
    modes = {entry["mode"] for entry in extra["layers"]}
    requested = {entry["id"]: entry["mode"] for entry in extra["layers"]}
    main41.require(requested == {layer: LAYER_MODE[layer] for layer in layers}, "extension format")
    extra["roms"] = [rom for rom in extra["roms"] if rom["mode"] in modes]
    extra["images"] = [image for image in extra["images"] if modes and
                       (not image["file"].startswith("iq2s_") or "iq2s" in modes) and
                       (not image["file"].startswith("xxs_") or "xxs" in modes)]
    others = {item["at"]: item for item in base["other"]}
    pools = {pool["index"]: pool for pool in base["pools"]}
    for entry in extra["layers"]:
        pd = entry["pd"]
        main41.require(pools[base["workspaces"][pd]]["bytes"] >= main41.WORKSPACE_BYTES + EXTRA_BYTES,
                       "extension workspace capacity")
        for src in entry["source"]:
            main41.require(others.pop(src["at"], None) == src and pools[src["pool"]]["pd"] == pd,
                           "extension source or original residency")
    base["other"] = list(others.values())
    return base, extra


def verify_extra(root, extra):
    assets = {}
    for item in extra["images"]:
        name = item["file"]
        elf_name = name.removesuffix(".bin") + ".elf"
        elf = root / elf_name
        extent = elf.stat().st_size
        main41.require(4 <= extent <= 65536, f"ELF extent: {elf_name}")
        assets[elf_name] = main41.verified(root, elf_name, extent, item["elf_sha256"])
        main41.require(assets[elf_name][:4] == b"\x7fELF", f"ELF provenance: {elf_name}")
        blob = main41.verified(root, name, item["loader_bytes"], item["loader_sha256"])
        count = item["raw_bytes"]
        main41.require(sha256(blob[:count]).hexdigest() == item["raw_sha256"] and not any(blob[count:]),
                       f"image padding: {name}")
        assets[name] = blob
    for item in extra["roms"]:
        assets[item["file"]] = main41.verified(root, item["file"], item["bytes"], item["sha256"])
    return assets


def verify_base(root, contract):
    assets = {}
    for role, item in contract["images"].items():
        for suffix, size, pin in ((".elf", "elf_bytes", "elf_sha256"), (".bin", "loader_bytes", "loader_sha256")):
            name = role + suffix
            assets[name] = main41.verified(root, name, item[size], item[pin])
    for role, item in contract["constants"].items():
        name = role + ".bin"
        assets[name] = main41.verified(root, name, item["bytes"], item["sha256"])
    return assets


def render(base, extra, contract, extension_sha, extension_bytes):
    # Retain the original plan and append only the explicitly selected pure layers.
    lines = [main41.render(base, contract).decode(), "namespace plan {",
             "enum class Mode { iq2s, xxs };",
             "struct ExtraLayer { unsigned id,pd; Mode mode; Weight src[3]; const char *packed[2]; };",
             "constexpr std::array<ExtraLayer,%d> extra_layers={{" % len(extra["layers"])]
    for layer in extra["layers"]:
        src = ','.join('{%dULL,%dULL,%dULL,%dULL,"%s"}' % (w["at"], w["bytes"], w["pool"], w["offset"], w["sha256"])
                       for w in layer["source"])
        lines.append('{%d,%d,Mode::%s,{%s},{%s}},' % (layer["id"], layer["pd"], layer["mode"], src,
                                                    ','.join(map(json.dumps, layer["packed"]))))
    lines += ['}};', 'constexpr char extension_sha256[]="%s";' % extension_sha,
              'constexpr size_t extension_bytes=%d;' % extension_bytes,
              'constexpr uint64_t mixed_workspace_offset=%dULL;' % main41.WORKSPACE_BYTES,
              'constexpr uint64_t mixed_workspace_bytes=%dULL;' % EXTRA_BYTES,
              'struct ExtraImage { Image image; unsigned engine; };',
              'constexpr std::array<ExtraImage,%d> extra_images={{' % len(extra["images"])]
    for d in extra["images"]:
        lines.append('{{"%s","%s","%s",%d,%d,%d,{%s}},%d},' % (
            d["file"], d["symbol"], d["loader_sha256"], d["loader_bytes"], d["cores"], len(d["kinds"]),
            ','.join(map(str, d["kinds"])), 2 if d["engine"] == "sdnn" else 1))
    lines += ['}};', 'struct ExtraRom { Mode mode; const char *file,*sha; unsigned bytes; };',
              'constexpr std::array<ExtraRom,%d> extra_roms={{' % len(extra["roms"])]
    for d in extra["roms"]:
        lines.append('{Mode::%s,"%s","%s",%d},' % (d["mode"], d["file"], d["sha256"], d["bytes"]))
    return ('\n'.join(lines + ['}};', '}', ''])).encode()


def generate(base, extension, contract):
    ext = (json.dumps(extension, sort_keys=True, indent=2) + "\n").encode()
    return render(base, extension, contract, sha256(ext).hexdigest(), len(ext)), ext


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", type=Path, required=True)
    p.add_argument("--devices-sha256", required=True)
    p.add_argument("--main41-assets", type=Path, required=True)
    p.add_argument("--extra-assets", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--layers", nargs="*", type=int, default=[3], choices=LAYER_MODE)
    a = p.parse_args()
    try:
        base, extra = select(approved_json(a.devices, a.devices_sha256), a.layers)
        contract = main41.verify_assets(a.main41_assets)
        main41.require(a.extra_assets or not extra["images"], "--extra-assets is required when selecting new pure layers")
        files = verify_base(a.main41_assets, contract)
        if a.extra_assets:
            files.update(verify_extra(a.extra_assets, extra))
        plan, files["extension.json"] = generate(base, extra, contract)
        a.out.mkdir()
        (a.out / "assets").mkdir()
        for name, data in sorted(files.items()):
            with (a.out / "assets" / name).open("xb") as f:
                f.write(data)
        with (a.out / "plan.inc").open("xb") as f:
            f.write(plan)
        print(json.dumps({"plan_sha256": sha256(plan).hexdigest(),
                          "extension_sha256": sha256(files["extension.json"]).hexdigest()}, sort_keys=True))
    except (OSError, KeyError, ValueError) as error:
        p.exit(2, f"MAIN42 plan rejected: {error}\n")


if __name__ == "__main__":
    main()

