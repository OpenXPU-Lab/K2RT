"""Independently attribute the archived R3 PD1 event from original bytes."""
import argparse
import json
from pathlib import Path
import re

from image_review import digest, need


WINDOW = "bonsair3-short-01"
PINS = {
    WINDOW + ".json": "4bf6acb839e6cc680015bfa9ffd4d9fb7ce6762313a600ee731a3011365e08a1",
    "r3-sources-01.json": "db3bb44e265aba3e19fee3b7f117241d1370556b869368210d52cc7e73bede19",
    "r3-fault-01.json": "bd187bf7dfe3699ea61a1309f7130ab3d0c4facbcd94d140f261cdbca3be62dd",
    "r3-fault-02.json": "8c7ee1e95ef66069c39715b8ef0e343f2f9b0986467e1396422894c925c40a58",
    f"{WINDOW}/invocation.json": "b3c631f9aa484829e417b0713d21d9783ca1f0097721e0e1456db6d35ab21c72",
    f"{WINDOW}/samples.jsonl": "cf69356dbb4edd6bdcaf8a68e10bd031cfa11305bab1e12e5fa15778de92e35f",
    f"{WINDOW}/stdout.log": "04718ad7a30fec53f5a9111cdda550442bf84b6a0ca29be3c5079f1b97bf9dc5",
    f"{WINDOW}/stderr.log": "a0fb306b23c2df5885bf737730bb9176299d5da0796d3a3a457c0bd8a2ab7e21",
    f"{WINDOW}/before/snapshot.json": "37a8cfed33ce809ece2e7fefecd3c07efb30b74d17d340bbfbaf6bbff61d566c",
    f"{WINDOW}/process.json": "663e05b0deb3990be6bf1d24170f4beade90f7893e12a7edd126aaff28aa5973",
}
TASK = rb"tk=(\d+) \.name=(\w+)(?: \.ncl=(\d+) \.nco=(\d+))? \.addr=(0x[0-9a-f]+) \.ksz=(0x[0-9a-f]+)"


def pinned(path, sha):
    data = path.read_bytes()
    need(digest(data) == sha, "unrecognized evidence " + path.name)
    return data


def unpack(included, captured):
    source = bytes.fromhex(included["source_hex"])
    need(len(source) == included["size"] and digest(source) == included["sha256"], "damaged include")
    match = re.search(rb"k200_unpack6_code\[(\d+)\]\s*=\s*\{([0-9,\s]+)\};\s*"
                      rb'#define K200_UNPACK6_IMAGE_BYTES (\d+)\s*'
                      rb'static const char \* k200_unpack6_entry = "(\w+)";', source)
    need(match is not None, "unknown embedded entry")
    payload = bytes(map(int, re.findall(rb"\d+", match[2])))
    section = captured["section"].split()
    row = captured["symbol"].split()
    need(section[0] == "[16]" and section[1] == ".rodata" and row[3] == "OBJECT" and row[6] == "16" and
         row[7] == "_ZL17k200_unpack6_code" and
         int(section[4], 16) + int(row[1], 16) - int(section[3], 16) == captured["offset"],
         "embedded symbol offset mismatch")
    need(len(payload) == captured["size"] == int(match[1]) == int(match[3]) == int(row[2]) and
         payload == bytes.fromhex(captured["bytes_hex"]) and digest(payload) == captured["sha256"],
         "embedded payload mismatch")
    return dict(entry=match[4].decode("ascii"), size=len(payload), sha256=digest(payload),
                carrier_offset=captured["offset"])


def raw(record, pd, field):
    value = record["raw"][str(pd)][field]
    data = bytes.fromhex(value["raw_hex"])
    need(digest(data) == value["sha256"], "raw driver record mismatch")
    return data


def event(errtask, queue, journal):
    a, = re.findall(TASK, errtask)
    b, = re.findall(TASK, queue)
    c, = re.findall(TASK, journal)
    token, name, ncl, nco, address, size = a
    need(a == c and (token, name, address, size) == (b[0], b[1], b[4], b[5]) and
         b[2:4] == (b"", b""), "task evidence disagrees")
    clusters = re.findall(rb"cl-(\d+) token=" + token + rb" reason=0x1\n\.\.reason\[0\]: UND_INSTRUCTION", errtask)
    need(clusters == [b"0", b"1", b"2", b"3"] and ncl == b"4" and nco == b"16" and
         b"xpu1: err task, sess_id=7245 comm=bench_warm tq=5 tk=" + token in journal and
         b"TASK[1] sess_id=7245 tk=" + token in queue, "task provenance or topology mismatch")
    fields = rb"\.\.param\[(\d+)\]= (0x[0-9a-f]+)"
    raw_params = re.findall(fields, errtask)
    need(raw_params == re.findall(fields, queue) and [int(i) for i, _ in raw_params] == list(range(10)),
         "unexpected unpack parameter record")
    params = [int(value, 16) for _, value in raw_params]
    need(params[6:] == [17408, 5120, 40, 64], "unexpected unpack parameter shape")
    return dict(pd=1, queue=5, session=7245, token=int(token), entry=name.decode("ascii"),
                registered_address=address.decode("ascii"), registered_bytes=int(size, 16),
                clusters=4, cores=16, reason="UND_INSTRUCTION", params=params)


def audit(device, source):
    def load(name):
        return json.loads(pinned(device / name, PINS[name]))

    def run_file(name):
        key = f"{WINDOW}/{name}"
        return pinned(device / key, PINS[key])

    manifest, artifact = load(WINDOW + ".json"), load("r3-sources-01.json")
    boot, fault = load("r3-fault-01.json"), load("r3-fault-02.json")
    invocation, proc = load(f"{WINDOW}/invocation.json"), load(f"{WINDOW}/process.json")
    samples = [json.loads(line) for line in run_file("samples.jsonl").splitlines()]
    before = load(f"{WINDOW}/before/snapshot.json")
    need(all(x["shared_locks"] == manifest["locks"] for x in (boot, fault, artifact)),
         "original capture lock identity")
    identity = ("boot_id", "driver_srcversion", "pci")
    tail = (boot["before"], boot["after"], fault["before"], fault["after"],
            artifact["before"], artifact["after"])
    need(all(all(x[k] == before[k] for k in identity) for x in tail),
         "original capture identity changed")
    need(any(x["pid"] == proc["root_pid"] and x["exe"] == invocation["command"][0] and
             artifact["library"]["path"] in x["maps"] for x in samples[-1]["tree"]) and
         artifact["library"] in manifest["pins"], "mapped library identity missing")
    need([x["devices"]["1"]["state"] for x in samples] == ["RUNNING"] * (len(samples) - 1) + ["ERROR"] and
         all(x["devices"]["0"]["state"] == "RUNNING" for x in samples), "fault transition")
    issued = [[b - a for a, b in zip(before["devices"][str(pd)]["issued_by_queue"],
                                       samples[-1]["devices"][str(pd)]["issued_by_queue"])]
              for pd in range(2)]
    need(issued == [[8, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0]], "issued task delta")
    need(proc["code"] == -15 and all(x["status"] == "hold" for x in (boot, fault)) and
         artifact["after"]["devices"]["1"]["state"] == "ERROR", "historical hold missing")

    files = {Path(k).name: v for k, v in artifact["files"].items()}
    text = {}
    for name in ("k200_ternary_custom.h", "k200_sdnn_custom.cpp"):
        info = files[name]
        body = pinned(source / name, info["sha256"])
        text[name] = body
        lines = body.decode("utf-8").splitlines()
        need(len(body) == info["size"] and all(lines[int(i)-1] == line
             for i, line in info["lines"].items()), "source receipt excerpt disagreement")
    cpp = text["k200_sdnn_custom.cpp"]
    header = text["k200_ternary_custom.h"]
    code, = artifact["embedded"]
    need(code["symbol"] in artifact["symbols"]["lines"] and
         code["section"] in artifact["sections"]["lines"], "unbound host symbol receipt")
    embedded = unpack(files["unpack6_code.inc"], code)
    env = invocation["env"]
    env_text = pinned(device / manifest["guard"] / "r3env.tsv", manifest["control"]["r3env.tsv"])
    need(all(env.get(k) == v for k, v in (line.split("=", 1) for line in env_text.decode("ascii").splitlines())),
         "requested environment disagreement")
    out = run_file("stdout.log")
    err = run_file("stderr.log")
    need(invocation["command"][3:6] == ["128", "4", "512"] and
         env["GGML_K200_DECODE_FAST"] == "5" and "GGML_K200_DECODE_FAST_V8B_T" not in env and
         b"GGML_K200_DECODE_FAST_V8B_T" in cpp and
         b"if (g.decode_fast >= 4)" in cpp and b"g.ufn7 && (T == 1)" in cpp and
         b"kfn = use_v8b ? g.ufn7 : g.ufn6;" in cpp and b"xpu_launch_async(kfn)" in cpp and
         b"xpu_create_cl_func(&g.ufn6" in cpp and b"xpu_create_cl_func(&g.ufn7" in cpp and
         b"ith, true);" in header and b"if (cache && cache->ready)" in cpp and
         b"K200_DUAL_FFN_FAIL il=0 pd=1 T=128" in err and b"K200_SDNN_FALLBACK M=17408 K=5120" in out,
         "source selector or actual route disagreement")
    external = files["unpack8b.bin"]
    need(external in manifest["pins"] and external["path"] == env["GGML_K200_DECODE_FAST_IMAGE"],
         "external file identity disagreement")
    task = event(raw(fault, 1, "errtask"), raw(fault, 1, "tqinfo"), fault["journal"]["stdout"].encode("utf-8"))
    need(task["entry"] == embedded["entry"] and task["registered_bytes"] == embedded["size"] and
         raw(fault, 1, "errtask") == raw(boot, 1, "errtask"), "prefill image association mismatch")
    return dict(disposition="HOLD", historical_window=WINDOW, actual_task=task,
                prefill=dict(rows=128, layer=0, source_handle="g.ufn6", origin="embedded",
                             mapped_library=artifact["library"], host_image=embedded,
                             compiler_provenance=None, admission="rejected"),
                conditional_decode=dict(rows=1, source_handle="g.ufn7", origin="external",
                                        file_identity=external, entry=env["GGML_K200_DECODE_FAST_ENTRY"],
                                        observed_launch=False, actual_bytes=None,
                                        compiler_provenance=None, admission="rejected"),
                other_host_registration_images=["k200_ternary_unpack2n_code", "k200_v8merge_code",
                                                "k200_ternary_batch2_code"],
                fault_pc=None, device_readback_sha256=None, root_cause=None, recovered=False,
                first_error_ns_from_start=samples[-1]["t"] - proc["start"],
                prior_sample_ns_from_start=samples[-2]["t"] - proc["start"],
                queue_issued_delta=issued, historical_fault_residual_pages=fault["after"]["devices"]["1"]["hbm_pages"],
                verified_original_sha256=PINS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.device, args.source), indent=2))
    except (ValueError, TypeError, OSError, KeyError, IndexError) as error:
        parser.exit(2, f"REJECT: {error}\n")
