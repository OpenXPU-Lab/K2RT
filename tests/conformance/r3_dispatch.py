"""Offline reconstruction of the frozen R3 dual-FFN unpack selector. Never authorizes execution."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


WINDOW = "bonsair3-short-01"
MANIFEST = "4bf6acb839e6cc680015bfa9ffd4d9fb7ce6762313a600ee731a3011365e08a1"
SOURCES = "db3bb44e265aba3e19fee3b7f117241d1370556b869368210d52cc7e73bede19"
FAULT = "8c7ee1e95ef66069c39715b8ef0e343f2f9b0986467e1396422894c925c40a58"
INVOCATION = "b3c631f9aa484829e417b0713d21d9783ca1f0097721e0e1456db6d35ab21c72"
HEADER = "k200_ternary_custom.h"
CPP = "k200_sdnn_custom.cpp"
KNOWN = {
    HEADER: "3a603fbe1f53661ac6cb1cf1c8deb6f3ae398c830034748867ec2ad88b26d1e9",
    CPP: "a9697b8cbf4b3c72b229f2b8fb36874183fd37c9e551b95e33f5410631eaee4d",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    check(digest(data) == expected, "unrecognized evidence " + path.name)
    return data


def source_lines(name, data, receipt):
    check(digest(data) == receipt["sha256"] == KNOWN[name], "unknown source identity")
    lines = data.decode("utf8").splitlines()
    check(len(data) == receipt["size"] and receipt["lines"] and
          all(lines[int(n)-1] == s for n, s in receipt["lines"].items()), "source excerpt mismatch")
    return [""] + [line.split("//", 1)[0].strip() for line in lines]


def unpack_image(inc, obj):
    source = bytes.fromhex(inc["source_hex"])
    check(digest(source) == inc["sha256"] and len(source) == inc["size"], "include identity")
    match = re.search(rb"k200_unpack6_code\[(\d+)\]\s*=\s*\{([0-9,\s]+)\};\s*"
                      rb"#define K200_UNPACK6_IMAGE_BYTES (\d+)\s*"
                      rb'static const char \* k200_unpack6_entry = "(\w+)";', source)
    check(match is not None, "invalid include")
    data = bytes(int(n) for n in re.findall(rb"\d+", match[2]))
    check(data == bytes.fromhex(obj["bytes_hex"]) and len(data) == obj["size"] == int(match[1]) ==
          int(match[3]) == 1752 and digest(data) == obj["sha256"], "embedded image mismatch")
    return {"entry": match[4].decode("ascii"), "bytes": len(data), "sha256": digest(data)}


def selector(header, cpp):
    # Only these frozen files implement the rule below. No evaluation of arbitrary C++.
    check("T = dst->ne[1]" in header[371] and "T >= 2 && T <= 128" in header[379] and
          "T == 1 && k200_decode_fast_enabled()" in header[379] and
          "k200_sdnn_gemm(" in header[389] and "ith, true)" in header[568], "unknown FFN route")
    check("g.decode_fast =" in cpp[136] and "g.ufn6" in cpp[138] and "g.ufn7" in cpp[144] and
          "cache && cache->ready" in cpp[363] and "xpu_launch_async(kfn)" in cpp[381] and
          "GGML_K200_DECODE_FAST_V8B_T" in cpp[430], "unknown launch route")
    mode = re.fullmatch(r"if \(g.decode_fast >= (\d+)\) \{", cpp[375])
    row = re.fullmatch(r"const bool use_v8b = g.ufn7 && \(T == (\d+)\);", cpp[376])
    target = re.fullmatch(r"kfn = use_v8b \? (g\.ufn\d+) : (g\.ufn\d+);", cpp[377])
    check(mode and row and target, "unknown selector")
    return int(mode[1]), int(row[1]), target[1], target[2]


def select(rule, stage, rows, fast, external_bound, cache_ready):
    check(stage in ("prefill", "decode"), "unknown phase")
    check(type(rows) is int and rows == {"prefill": 128, "decode": 1}[stage], "wrong phase rows")
    check(fast == "5" and int(fast) >= rule[0], "unverified dispatch mode")
    check(external_bound is True, "external binding missing")
    check(type(cache_ready) is bool, "cache state unknown")
    if cache_ready:
        return "skip_unpack"
    return rule[2] if rows == rule[1] else rule[3]


def counterexamples(rule, cpp_data, cpp_info, inc, obj):
    cases = [
        ("swapped_prefill_T", lambda: select(rule, "prefill", 1, "5", True, False)),
        ("swapped_decode_T", lambda: select(rule, "decode", 128, "5", True, False)),
        ("unknown_phase", lambda: select(rule, "other", 1, "5", True, False)),
        ("unverified_mode", lambda: select(rule, "decode", 1, "3", True, False)),
        ("missing_binding", lambda: select(rule, "decode", 1, "5", None, False)),
        ("unknown_cache", lambda: select(rule, "prefill", 128, "5", True, None)),
        ("unknown_cpp", lambda: source_lines(CPP, cpp_data + b"\n", cpp_info)),
        ("missing_image", lambda: unpack_image(inc, dict(obj, bytes_hex=""))),
    ]
    rejected = {}
    for name, attempt in cases:
        try:
            attempt()
        except ValueError as error:
            rejected[name] = str(error)
        else:
            raise ValueError("accepted counterexample " + name)
    return rejected


def review(device, source):
    run = device / WINDOW
    manifest = json.loads(pinned(device / (WINDOW + ".json"), MANIFEST))
    inv = json.loads(pinned(run / "invocation.json", INVOCATION))
    archive = json.loads(pinned(device / "r3-sources-01.json", SOURCES))
    fault = json.loads(pinned(device / "r3-fault-02.json", FAULT))
    summary = json.loads((run / "summary.json").read_bytes())
    check(summary["manifest"]["sha256"] == MANIFEST and summary["status"] == "hold" and
          summary["safe"] is False and inv["command"][3:6] == ["128", "4", "512"], "request")
    env_data = pinned(device / manifest["guard"] / "r3env.tsv", manifest["control"]["r3env.tsv"])
    env = dict(line.split("=", 1) for line in env_data.decode("ascii").splitlines())
    check(all(inv["env"].get(k) == v for k, v in env.items()) and
          "GGML_K200_DECODE_FAST_V8B_T" not in inv["env"] and
          env["GGML_K200_DUAL_FFN"] == env["GGML_K200_TERNARY_SDNN"] == "1", "dispatch environment")
    files = {Path(path).name: item for path, item in archive["files"].items()}
    cpp_data = (source / CPP).read_bytes()
    header = source_lines(HEADER, (source / HEADER).read_bytes(), files[HEADER])
    cpp = source_lines(CPP, cpp_data, files[CPP])
    rule = selector(header, cpp)
    library = archive["library"]
    sample = json.loads((run / "samples.jsonl").read_bytes().splitlines()[-1])
    check(library in manifest["pins"] and any(proc["pid"] == 43122 and proc["exe"] == inv["command"][0]
          and library["path"] in proc["maps"] for proc in sample["tree"]), "mapped library identity")
    external = files["unpack8b.bin"]
    check(external in manifest["pins"] and env["GGML_K200_DECODE_FAST_IMAGE"] == external["path"],
          "missing external image pin")
    inc = files["unpack6_code.inc"]
    obj, = archive["embedded"]
    check(archive["entry"] == 1 and obj["symbol"] in archive["symbols"]["lines"] and
          obj["section"] in archive["sections"]["lines"], "missing symbol")
    embedded = unpack_image(inc, obj)
    external_info = dict(entry=env["GGML_K200_DECODE_FAST_ENTRY"], bytes=external["size"],
                         sha256=external["sha256"], path=external["path"])
    stdout = (run / "stdout.log").read_bytes()
    stderr = (run / "stderr.log").read_bytes()
    check(sorted(re.findall(rb"K200_SDNN_INIT pd=(\d+) .*decode_fast=(\d+)", stdout)) ==
          [(b"0", b"5"), (b"1", b"5")], "initialization evidence")
    failure = re.findall(rb"K200_DUAL_FFN_FAIL il=0 pd=1 T=(\d+)", stderr)
    check(failure == [inv["command"][3].encode("ascii")], "prefill T disagrees with request")
    task = bytes.fromhex(fault["raw"]["1"]["errtask"]["raw_hex"])
    reported = re.search(rb"ETASK tk=2131810 \.name=(\w+).*?\.ksz=(0x[0-9a-f]+)", task)
    check(reported and reported[1].decode("ascii") == embedded["entry"] and
          int(reported[2], 16) == embedded["bytes"], "task name or size mismatch")
    mode = env["GGML_K200_DECODE_FAST"]
    prefill = select(rule, "prefill", int(failure[0]), mode, True, False)
    decode = select(rule, "decode", 1, mode, True, False)
    check((prefill, decode) == ("g.ufn6", "g.ufn7"), "unrecognized phase binding")
    pinned_hashes = {row["sha256"] for row in manifest["pins"]}
    missing = [name for name, value in {**KNOWN, "unpack6_code.inc": inc["sha256"],
               "k200_unpack6_code": embedded["sha256"]}.items() if value not in pinned_hashes]
    return dict(
        status="HOLD_PHYSICAL_CARD", scope="Frozen R3 dual FFN unpack only. Offline diagnostic.",
        window=WINDOW, requested=dict(prompt=128, output_cap=4, context=512),
        source_sha256=KNOWN, mapped_library_sha256=library["sha256"],
        manifest_sha256=MANIFEST, invocation_sha256=INVOCATION, source_receipt_sha256=SOURCES,
        fast_mode=int(mode), selector_lines={str(i): cpp[i] for i in (363, 375, 376, 377, 381)},
        routes=[
            dict(phase="prefill", rows=128, handle=prefill, image=embedded,
                 evidence="PD1 layer 0 fault task 2131810 matched entry and size. No device image readback."),
            dict(phase="decode", rows=1, handle=decode, image=external_info,
                 evidence="Conditional selection on entry into unpack. Decode was not reached.",
                 external_file_evidence="Recorded file identity and configuration only."),
        ],
        ready_cache_behavior=select(rule, "decode", 1, mode, True, True),
        omitted_from_original_individual_pins=missing,
        original_pins_cover_library_and_external_file=True,
        other_init_bindings_without_individual_byte_proof=[
            "k200_ternary_batch2_code", "k200_ternary_unpack2n_code", "k200_v8merge_code"],
        binding_scope="Initialization is separate from launch. Multirow v8b merge flag absent.",
        rejected_counterexamples=counterexamples(rule, cpp_data, files[CPP], inc, obj),
        device_image_sha256=None, root_cause_proven=False, recovery_verified=False,
        deployment_authorized=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", type=Path)
    parser.add_argument("--source", type=Path, help="Folder containing the two frozen C++ source files")
    args = parser.parse_args()
    try:
        result = review(args.device, args.source or args.device.parent / "prior/r3-source")
    except (KeyError, IndexError, OSError, ValueError, TypeError) as error:
        parser.exit(2, "REJECT: " + str(error) + "\n")
    print(json.dumps(result, indent=2))
