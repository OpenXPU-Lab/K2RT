#!/usr/bin/env python3
"""Validate a path-free deployment manifest and write MAIN41's private plan.inc."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


ROLES = ("encode", "decode12", "sdnn", "fold", "combine", "group13")
CONSTANTS = ("rom12", "u_gu", "u_down", "params")
BANKS = ("gate", "up", "down")
LAYOUTS = ([2048, 512, 256], [2048, 512, 256], [512, 2048, 256])
BANK_BYTES = 115343360
SLOT_BYTES = (8192, 64, 3136, 131072, 65536, 64, 9216, 320, 4416, 24576, 2048, 10240,
              9568256, 2097152, 4784128, 1048576, 32768, 16384, 65536, 8192)
WORKSPACE_BYTES = sum((length + 255) & ~255 for length in SLOT_BYTES)
SHA = re.compile(r"[a-f0-9]{64}\Z")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def one_object(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "duplicate JSON key")
    return out


def parse(data):
    return json.loads(data, object_pairs_hook=one_object)


def keys(obj, *expected):
    require(type(obj) is dict and obj.keys() == set(expected), f"expected keys {expected}")


def number(value, lo, hi, label):
    require(type(value) is int and lo <= value <= hi, f"invalid {label}")
    return value


def hex_digest(text):
    require(type(text) is str and SHA.fullmatch(text), "invalid SHA-256")
    return text


def ranges(entries, label):
    end = 0
    for offset, length in sorted(entries):
        require(offset >= end, f"overlapping {label}")
        end = offset + length


def claim(w, size, pools, workspaces, source, resident, layer_pd=None):
    extra = ("format", "shape") if layer_pd is not None else ()
    keys(w, "at", "bytes", "pool", "offset", "sha256", *extra)
    at = number(w["at"], 0, size - 1, "source offset")
    length = number(w["bytes"], 1, size - at, "source extent")
    pool = number(w["pool"], 0, len(pools) - 1, "pool id")
    require(pool not in workspaces, "weight in workspace pool")
    capacity = pools[pool]["bytes"]
    offset = number(w["offset"], 0, capacity - length, "resident extent")
    require(offset % 256 == 0, "unaligned resident view")
    if layer_pd is not None:
        require(length == BANK_BYTES and w["format"] == "IQ3_S" and pools[pool]["pd"] == layer_pd,
                "incompatible expert weight, format, extent or PD")
    hex_digest(w["sha256"])
    source.append((at, length))
    resident[pool].append((offset, length))


def validate(plan):
    keys(plan, "schema", "model", "devices", "pools", "workspaces", "layers", "other")
    require(plan["schema"] == "k2rt.main41.plan.v1", "wrong schema")
    keys(plan["model"], "bytes", "sha256")
    size = number(plan["model"]["bytes"], 1, (1 << 63) - 1, "model bytes")
    hex_digest(plan["model"]["sha256"])
    devices = plan["devices"]
    require(type(devices) is list and len(devices) == 2, "two devices required")
    for pd, dev in enumerate(devices):
        keys(dev, "pd", "ordinal", "pci", "model")
        require(number(dev["pd"], 0, 1, "PD") == pd, "order devices by PD")
        number(dev["ordinal"], 0, (1 << 31) - 1, "ordinal")
        number(dev["pci"], 0, (1 << 32) - 1, "PCI")
        number(dev["model"], 0, (1 << 64) - 1, "model attribute")
    require(devices[0]["ordinal"] != devices[1]["ordinal"], "duplicate ordinal")
    ordered_pools = plan["pools"]
    require(type(ordered_pools) is list and 2 <= len(ordered_pools) <= 64, "pool count")
    pools = {}
    for pool in ordered_pools:
        keys(pool, "index", "pd", "bytes")
        index = number(pool["index"], 0, len(ordered_pools) - 1, "pool index")
        require(index not in pools, "duplicate pool index")
        number(pool["pd"], 0, 1, "pool PD")
        number(pool["bytes"], 1, 1 << 32, "pool size")
        pools[index] = pool
    require(all(sum(p["pd"] == pd for p in pools.values()) <= 32 for pd in (0, 1)), "PD pool limit")
    workspaces = plan["workspaces"]
    require(type(workspaces) is list and len(workspaces) == 2, "two workspace indices required")
    for pd, item in enumerate(workspaces):
        pool = pools[number(item, 0, len(pools) - 1, "workspace index")]
        require(pool["pd"] == pd and pool["bytes"] >= WORKSPACE_BYTES, "workspace PD or capacity")
    source = []
    resident = {p: [] for p in pools}
    seen = set()
    require(type(plan["layers"]) is list and plan["layers"], "missing expert layers")
    for layer in plan["layers"]:
        keys(layer, "id", "pd", *BANKS, "id13")
        layer_id = number(layer["id"], 0, (1 << 32) - 1, "layer id")
        require(layer_id not in seen, "duplicate layer")
        seen.add(layer_id)
        pd = number(layer["pd"], 0, 1, "layer PD")
        for bank, shape in zip(BANKS, LAYOUTS):
            w = layer[bank]
            claim(w, size, pools, workspaces, source, resident, layer_pd=pd)
            require(type(w["shape"]) is list and all(type(n) is int for n in w["shape"]) and
                    w["shape"] == shape, "expert shape")
        keys(layer["id13"], "gu0", "gu1", "down")
        for digest in layer["id13"].values():
            hex_digest(digest)
    require(type(plan["other"]) is list, "invalid other weights")
    for w in plan["other"]:
        claim(w, size, pools, workspaces, source, resident)
    ranges(source, "model ranges")
    for entries in resident.values():
        ranges(entries, "resident ranges")


def deployment(model_plan, device_map):
    keys(model_plan, "schema", "model", "pools", "workspaces", "layers", "other")
    keys(device_map, "schema", "devices")
    require(device_map["schema"] == "k2rt.main41.devices.v1", "wrong device map schema")
    return {**model_plan, "devices": device_map["devices"]}


def verified(root, name, length, digest):
    item = root / name
    require(item.is_file() and not item.is_symlink() and item.stat().st_size == length, f"bad asset {name}")
    data = item.read_bytes()
    require(len(data) == length and sha256(data).hexdigest() == digest, f"asset SHA-256 mismatch: {name}")
    return data


def verify_assets(root):
    contract = parse(Path(__file__).with_name("kernels.json").read_bytes())
    keys(contract, "images", "constants")
    keys(contract["images"], *ROLES)
    keys(contract["constants"], *CONSTANTS)
    for role in ROLES:
        image = contract["images"][role]
        data = verified(root, role + ".elf", image["elf_bytes"], image["elf_sha256"])
        require(data[:4] == b"\x7fELF", "image is missing its ELF provenance")
        data = verified(root, role + ".bin", image["loader_bytes"], image["loader_sha256"])
        raw = image["raw_bytes"]
        require(sha256(data[:raw]).hexdigest() == image["raw_sha256"] and not any(data[raw:]),
                f"raw image or padding mismatch: {role}")
    for name in CONSTANTS:
        pin = contract["constants"][name]
        verified(root, name + ".bin", pin["bytes"], pin["sha256"])
    return contract


def render(plan, contract):
    def weight(w):
        return '{%dULL,%dULL,%dULL,%dULL,"%s"}' % (w["at"], w["bytes"], w["pool"], w["offset"], w["sha256"])

    model = plan["model"]
    lines = ['// Generated MAIN41 deployment constants. Do not edit.', '#pragma once', '#include <array>',
             '#include <stdint.h>', 'namespace plan {',
             'constexpr uint64_t model_bytes=%dULL;' % model["bytes"],
             'constexpr char model_sha256[]="%s";' % model["sha256"],
             'struct Device { uint32_t pd; int32_t ordinal; uint64_t pci,model; };',
             'constexpr Device devices[]={']
    lines.extend('{%d,%d,%dULL,%dULL},' % tuple(d[k] for k in ("pd", "ordinal", "pci", "model"))
                 for d in plan["devices"])
    lines += ['};', 'struct Pool { unsigned index,pd; uint64_t bytes; };', 'constexpr Pool pools[]={']
    lines.extend('{%d,%d,%dULL},' % tuple(p[k] for k in ("index", "pd", "bytes")) for p in plan["pools"])
    lines += ['};', 'struct Weight { uint64_t at,size,slot,offset; const char *sha; };',
              'struct Layer { unsigned id,pd; Weight src[3]; const char *packed[3]; };', 'constexpr Layer layers[]={']
    for layer in plan["layers"]:
        source = ','.join(weight(layer[bank]) for bank in BANKS)
        packed = ','.join(json.dumps(layer["id13"][key]) for key in ("gu0", "gu1", "down"))
        lines.append('{%d,%d,{%s},{%s}},' % (layer["id"], layer["pd"], source, packed))
    lines += ['};', 'constexpr std::array<Weight,%d> other={{' % len(plan["other"])]
    lines.extend(weight(w) + ',' for w in plan["other"])
    lines += ['}};', 'constexpr unsigned workspace[]={%d,%d};' % tuple(plan["workspaces"]),
              'struct Image { const char *file,*symbol,*sha; unsigned bytes,cores,count; uint8_t kinds[17]; };',
              'constexpr Image images[]={']
    for name in ROLES:
        image = contract["images"][name]
        lines.append('{"%s.bin","%s","%s",%d,%d,%d,{%s}},' % (
            name, image["symbol"], image["loader_sha256"], image["loader_bytes"], image["cores"], len(image["kinds"]),
            ','.join(map(str, image["kinds"]))))
    lines += ['};', 'struct Constant { const char *file,*sha; };', 'constexpr Constant constants[]={']
    lines.extend('{"%s.bin","%s"},' % (name, contract["constants"][name]["sha256"]) for name in CONSTANTS)
    return ('\n'.join(lines + ['};', '}', ''])).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True, help="independently approved manifest digest")
    p.add_argument("--devices", type=Path, required=True)
    p.add_argument("--devices-sha256", required=True, help="independently approved device-map digest")
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    try:
        data = a.manifest.read_bytes()
        require(sha256(data).hexdigest() == hex_digest(a.manifest_sha256), "manifest SHA-256 mismatch")
        devices = a.devices.read_bytes()
        require(sha256(devices).hexdigest() == hex_digest(a.devices_sha256), "device map SHA-256 mismatch")
        plan = deployment(parse(data), parse(devices))
        validate(plan)
        emitted = render(plan, verify_assets(a.assets))
        with a.out.open("xb") as f:
            f.write(emitted)
    except (OSError, ValueError) as err:
        p.exit(2, f"plan rejected: {err}\n")
    print(sha256(emitted).hexdigest())


if __name__ == "__main__":
    main()
