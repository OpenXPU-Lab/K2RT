"""Review fixed K2RT image profiles and generate their loader policy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys
import tarfile


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path.insert(0, str(SRC / "tools/kl1"))
from extract_image import image as extract_kernel

CATALOG = HERE / "image_catalog.json"
FILE_LINE = re.compile(rb"^([a-f0-9]{64})  (\S+)\r?$", re.M)
FIELDS = ("origin", "entry", "phase", "stage", "pd", "pci", "rows", "k", "m", "experts",
          "clusters", "cores", "words", "pc")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def catalog():
    data = json.loads(CATALOG.read_bytes())
    need(data["schema"] == 1, "unknown image policy version")
    return data


def symbol(blob, want, kind, *, wide):
    """Read the unique ELF symbol and the bytes covered by its section."""
    need(blob[:7] == (b"\x7fELF\x02\x01\x01" if wide else b"\x7fELF\x01\x01\x01"),
         "wrong ELF class")
    section_offset = struct.unpack_from("<Q" if wide else "<I", blob, 40 if wide else 32)[0]
    step, count, name_index = struct.unpack_from("<HHH", blob, 58 if wide else 46)
    fmt = "<IIQQQQIIQQ" if wide else "<10I"
    need(step == struct.calcsize(fmt) and 0 < name_index < count and
         section_offset + step * count <= len(blob), "invalid section table")
    sections = [struct.unpack_from(fmt, blob, section_offset + i * step) for i in range(count)]

    def contents(row):
        start, size = row[4:6]
        need(start + size <= len(blob), "truncated ELF section")
        return blob[start:start + size]

    def name(table, index):
        end = table.find(b"\0", index)
        need(end >= index, "invalid ELF string")
        return table[index:end]

    if not wide:
        need(all(row[1] not in (4, 9) for row in sections), "image has relocations")
    hits = []
    for row in sections:
        if row[1] != 2:
            continue
        need(row[6] < count and sections[row[6]][1] == 3, "invalid symbol strings")
        strings = contents(sections[row[6]])
        sym_fmt = "<IBBHQQ" if wide else "<IIIBBH"
        need(row[9] == struct.calcsize(sym_fmt), "invalid symbol size")
        for record in struct.iter_unpack(sym_fmt, contents(row)):
            if wide:
                idx, info, _, section, addr, size = record
            else:
                idx, addr, size, info, _, section = record
            if name(strings, idx) != want.encode("ascii"):
                continue
            need(info & 15 == kind and 0 < section < count and size > 0, "bad symbol type or extent")
            storage = sections[section]
            relative = addr - storage[3]
            raw = contents(storage)
            need(0 <= relative <= len(raw) - size, "symbol outside section")
            hits.append((name(contents(sections[name_index]), storage[0]).decode("ascii"), addr,
                         storage[4] + relative, raw[relative:relative + size]))
    need(len(hits) == 1, "missing or ambiguous ELF symbol " + want)
    return hits[0]


def read_files(profile, root, overrides=None):
    files = {}
    for name, record in profile["files"].items():
        path = (overrides or {}).get(name, root / record["path"])
        files[name] = path.read_bytes()
        need(digest(files[name]) == record["sha256"], "unrecognized artifact " + name)
    return files


def review_bytes(profile, actual, use, files, tools):
    known = profile["route"]
    need(set(actual) == set(FIELDS) and all(type(actual[k]) is type(known[k]) for k in FIELDS) and
         actual == known, "image route mismatch")
    need(use in profile["uses"], "unsupported image use")
    need(set(files) == set(profile["files"]), "missing compiler or image artifact")
    for kind, record in profile["files"].items():
        need(digest(files[kind]) == record["sha256"], "unrecognized artifact " + kind)

    # The pinned historical tool log links the concrete input, IR and outputs.
    log = {Path(raw.decode("ascii")).name: h.decode("ascii")
           for h, raw in FILE_LINE.findall(files["receipt"])}
    source = "project.xpu" if actual["origin"] == "external" else "transport.xpu"
    evidence = {"source": source, "ir": None, "elf": None, "payload": None, "asm": None}
    for key in ("lower", "arithmetic", "array"):
        if key in files:
            evidence[key] = None
    for key, split in evidence.items():
        artifact = split or Path(profile["files"][key]["path"]).name
        need(log.get(artifact) == digest(files[key]), "artifact absent from build receipt: " + key)
    for tool, expected in tools.items():
        if tool != "llvm-objcopy" or actual["origin"] != "external":
            need(log.get(tool) == expected, "unrecognized compiler tool " + tool)

    section, entry, _, function = symbol(files["elf"], actual["entry"], 2, wide=False)
    start_section, start, _, thunk = symbol(files["elf"], "_start", 2, wide=False)
    payload = extract_kernel(files["elf"])
    need(section == start_section == "KERNEL" and start == actual["pc"] == 0 and
         entry == len(thunk) == 4 and thunk + function == payload == files["payload"] and
         payload[-4:] == b"\x01\x00\x00\xfc", "linked entry or KERNEL payload mismatch")
    signature = rb"(?m)^define [^\n]* xpu_kernel void @" + actual["entry"].encode("ascii")
    pointers = rb"i32 addrspace\(1\)\* %\d+, i32 addrspace\(1\)\* %\d+, "
    pointers += (rb"float" if actual["origin"] == "external" else rb"i32") + rb" addrspace\(1\)\* %\d+"
    need(re.search(signature + rb"\(" + pointers + rb"\)", files["ir"]), "target IR kernel ABI mismatch")
    if "entry" in files:
        need(files["entry"].strip() == actual["entry"].encode("ascii"), "entry receipt mismatch")
    carrier = None
    if actual["origin"] == "embedded":
        section, _, offset, embedded = symbol(files["carrier"], "q1_image", 1, wide=True)
        array = re.search(rb"\bq1_image\[\] = \{([\s0-9a-fx,]+)\};", files["array"])
        need(section == ".rodata" and array is not None and embedded == payload ==
             bytes(int(x, 16) for x in re.findall(rb"0x([a-f0-9]{2})", array[1])),
             "embedded source, symbol and linked payload disagree")
        carrier = dict(sha256=digest(files["carrier"]), symbol="q1_image", offset=offset)
    elif actual["origin"] == "generated":
        need(files["arithmetic"].rstrip() in files["ir"], "generated arithmetic absent from target IR")
    else:
        need(actual["origin"] == "external", "unknown origin")

    need(0 < len(payload) == profile["payload"] <= 16384, "unexpected payload size")
    transfer = payload + bytes(-len(payload) % 64)
    need(len(transfer) == profile["extent"] and digest(transfer) == profile["extent_sha256"],
         "unexpected upload extent")
    return dict(route=actual, use=use, payload_bytes=len(payload), payload_sha256=digest(payload),
                transfer_bytes=len(transfer), transfer_sha256=digest(transfer),
                compiler_receipt_sha256=digest(files["receipt"]), carrier=carrier,
                evidence="host_static", device_execution_authorized=False)


def verify_toolchain(root, spec):
    path = root / spec["path"]
    with path.open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
        need(checksum.hexdigest() == spec["sha256"], "tool archive digest")
    by_path = {"source-package-v3/toolchain/xtdk/bin/" + k: v for k, v in spec["tools"].items()}
    observed = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name in by_path:
                need(member.isfile() and member.name not in observed, "invalid tool archive member")
                value = digest(archive.extractfile(member).read())
                need(value == by_path[member.name], "tool byte mismatch " + member.name)
                observed[member.name] = value
            if observed == by_path:
                break
    need(observed == by_path, "missing tools")
    return dict(archive_sha256=spec["sha256"], tool_count=len(observed))


def iq2_header(profile):
    actual = profile["route"]
    route = ", ".join(
        "." + field + "=" + (
            "IMAGE_" + actual[field].upper() if field == "origin" else json.dumps(actual[field]))
        for field in FIELDS)
    uses = "|".join("IMAGE_" + use.upper() for use in profile["uses"])
    return (
        "/* Generated from reviewed IQ2 compiler artifacts by image_review.py. */\n"
        "#ifndef K2RT_IQ2_IMAGE_POLICY_H\n#define K2RT_IQ2_IMAGE_POLICY_H\n"
        "static const struct image_policy iq2_image_policy={\n"
        f"    .route={{{route}}},\n"
        f"    .uses={uses}, .payload={profile['payload']}, .extent={profile['extent']},\n"
        f"    .payload_sha=\"{profile['files']['payload']['sha256']}\",\n"
        f"    .extent_sha=\"{profile['extent_sha256']}\"\n"
        "};\n#endif\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--verify-tools", action="store_true")
    parser.add_argument("--iq2-kernel-dir", type=Path)
    parser.add_argument("--emit-iq2-header", type=Path)
    args = parser.parse_args()
    data = catalog()
    tools = data["toolchain"]["tools"]
    profiles = data["profiles"]
    try:
        need(args.root is not None or (args.iq2_kernel_dir is not None and not args.verify_tools),
             "--root is required for archived image or toolchain checks")
        if args.iq2_kernel_dir is not None:
            profile = profiles["iq2-external"]
            overrides = {"source": SRC / "tensor/grouped_iq/project.xpu",
                         "recipe": SRC / "tensor/grouped_iq/kernel.sh"}
            overrides.update({k: args.iq2_kernel_dir / Path(v["path"]).name
                              for k, v in profile["files"].items() if k not in overrides})
            files = read_files(profile, args.root or SRC, overrides)
            report = {"iq2-external": review_bytes(profile, profile["route"], "dispatch", files, tools)}
            if args.emit_iq2_header:
                args.emit_iq2_header.write_bytes(iq2_header(profile).encode("ascii"))
        else:
            need(args.emit_iq2_header is None, "header emission requires real IQ2 compiler output")
            report = {name: review_bytes(p, p["route"], "dispatch", read_files(p, args.root), tools)
                      for name, p in profiles.items()}
        if args.verify_tools:
            report["toolchain"] = verify_toolchain(args.root, data["toolchain"])
    except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error, tarfile.TarError) as exc:
        parser.exit(2, f"REJECT: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
