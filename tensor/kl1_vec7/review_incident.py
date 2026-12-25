"""Associate archived task evidence with the code image without a device call."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import re
from struct import pack, unpack

from static_gate import instruction_records, require_decoded, require_image


TOKEN = 2202778
ENTRY = "k2rt_matrix_encode_triple_vec_fix"
WORD = bytes.fromhex("ab22030a")
OFFSET = 0x968
FAULT_IMAGE = "3fc09d09b4e78c97ac1c6c7d53fda2e35c7391d76b59acbedb0dcb36ed69c979"
TASK = rb"tk=(\d+) \.name=(\w+)(?: \.ncl=(\d+) \.nco=(\d+))? \.addr=(0x[0-9a-f]+) \.ksz=(0x[0-9a-f]+)"


def digest(data):
    return sha256(data).hexdigest()


def need(ok, description):
    if not ok:
        raise ValueError(description)


def raw(record, pd, name):
    revision = record["raw"][str(pd)][name]
    data = bytes.fromhex(revision["raw_hex"])
    need(len(data) == revision["size"] and digest(data) == revision["sha256"], f"raw {name} identity")
    return data


def parsed(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith('{"event": "vec7_')]


def f32(value):
    return unpack("<f", pack("<f", value))[0]


def reject(run, expected):
    try:
        run()
    except ValueError as error:
        need(expected in str(error), str(error))
        return str(error)
    raise ValueError("expected an offline rejection")


def audit(work):
    evidence = work / "evidence"
    orig = evidence / "vec7"
    fix = evidence / "vec7fix"
    spec = spec_from_file_location("vec_extract", work / "src/tools/kl1/extract_image.py")
    extract = module_from_spec(spec)
    spec.loader.exec_module(extract)
    fault_raw = (evidence / "mx7fault-fault.json").read_bytes()
    receipt_raw = (evidence / "mx7fixq/receipt.json").read_bytes()
    fault = json.loads(fault_raw)
    receipt = json.loads(receipt_raw)
    case, = receipt["cases"]
    begin, = [row for row in parsed(case["stdout"]) if row["event"] == "vec7_start"]
    need(not receipt["passed"] and case["request"]["id"] == "vec7-deep-fix-pd0-order0" and
         [row["status"] for row in parsed(case["stdout"]) if row["event"] == "vec7_close"] == [-3] and
         not any(row["event"] == "vec7_round" for row in parsed(case["stdout"])), "failed wait and retained close")
    need(case["pre"]["devices"]["0"]["state"] == "RUNNING" and case["post"]["devices"]["0"]["state"] == "ERROR" and
         case["post"]["devices"]["1"]["state"] == "RUNNING", "observed PD states")
    need(begin["images"]["fix"] == receipt["files"]["vec7/fix.bin"] == FAULT_IMAGE, "staged image identity")
    fixture_pin = receipt["files"]["src/tensor/kl1_vec7/component.py"]
    fixture_source = (work / "inputs" / fixture_pin).read_bytes()
    deep_branch, = re.findall(rb'if source == "deep":\n(.*?)\n        return value', fixture_source, re.S)
    need(digest(fixture_source) == fixture_pin and b"2.0 ** -106" in deep_branch and
         b"value[0] = np.nextafter(np.float32(0), np.float32(1))" in deep_branch, "pinned deep stimulus")
    hi = 2.0 ** -103
    factor = f32(127 / 32000)
    lo = f32(hi * factor)
    third = f32(lo * factor)
    meta = pack("<48f16I", *([hi] * 16 + [lo] * 16 + [third] * 16), *([0] * 16))
    need(digest(meta) == begin["metadata_sha256"], "deep fixture selects guarded subnormal branch")

    err = raw(fault, 0, "errtask")
    tq = raw(fault, 0, "tqinfo")
    journal = fault["journal"]["stdout"].encode()
    need(err == bytes.fromhex(case["post"]["devices"]["0"]["fault_task"]), "window/fault snapshot identity")
    a, = re.findall(TASK, err)
    b, = re.findall(TASK, tq)
    c, = re.findall(TASK, journal)
    need(a == c and a[:2] == b[:2] and a[4:] == b[4:], "device task crosscheck")
    token, entry, clusters, cores, address, size = a
    need(int(token) == TOKEN and entry.decode() == ENTRY and clusters == b"4" and cores == b"16" and
         b"cl-0 token=" + token + b" reason=0x1\n..reason[0]: UND_INSTRUCTION\n" in err and
         b"xpu0: err task, sess_id=2077 comm=python tq=5 tk=" + token in journal and
         b"TASK[1] sess_id=2077 tk=" + token in tq, "task fault identity")
    vals = rb"\.\.param\[(\d+)\]= (0x[0-9a-f]+)"
    params = re.findall(vals, err)
    need(params == re.findall(vals, tq) and [int(i) for i, _ in params] == list(range(15)), "parameter ABI")
    args = [int(v, 16) for _, v in params]
    need(args[12:] == [2048, 1, 1], "deep fixture geometry")
    ptrs = [(args[i + 1] << 32) | args[i] for i in range(0, 12, 2)]
    spans = (8192, 4096, 2048, 2048, 2048, 256)
    need(all(not p % 64 and (p + n - 1) >> 32 == p >> 32 for p, n in zip(ptrs, spans, strict=True)) and
         all(p + n <= x for p, n, x in zip(ptrs[:-1], spans[:-1], ptrs[1:], strict=True)), "argument address ranges")

    images = {}
    for arm in ("a", "b"):
        name = f"cold-{arm}"
        folder = fix / name
        payload = (folder / "fix.bin").read_bytes()
        elf = (folder / "fix.elf").read_bytes()
        llvm = (folder / "fix.ll").read_text(encoding="utf-8")
        asm = (folder / "fix.asm").read_text(encoding="utf-8")
        need(digest(payload) == receipt["files"][f"vec7/{name}/fix.bin"] == FAULT_IMAGE and
             digest(elf) == receipt["files"][f"vec7/{name}/fix.elf"] and extract.image(elf) == payload,
             "cold-build and KERNEL identity")
        need(len(payload) == 7204 and (len(payload) + 63) & ~63 == int(size, 16), "device padded size")
        need(llvm.count(" = uitofp i32 %191 to float") == 1 and "xpu-baidu-none-gnu" in llvm,
             "IR integer-to-float operation")
        words = instruction_records(payload, asm)
        unknown = [(off, word.hex()) for off, word, mnemonic in words if mnemonic == "<unknown>"]
        need(unknown == [(OFFSET, WORD.hex())] and payload[OFFSET:OFFSET + 4] == WORD, "unsupported encoding witness")
        images[name] = dict(payload_sha256=digest(payload), elf_sha256=digest(elf), llvm_sha256=digest(llvm.encode()),
                            decode_rejection=reject(lambda: require_decoded(payload, asm), "0x968=0x0a0322ab"))
    need(images["cold-a"] == images["cold-b"], "closed rebuild discrepancies")
    for arm in ("scan", "vec", "short", "cluster"):
        folder = orig / "cold-a"
        require_decoded((folder / (arm + ".bin")).read_bytes(), (folder / (arm + ".asm")).read_text(encoding="utf-8"))
    control = (orig / "cold-a/scan.bin").read_bytes()
    control_asm = (orig / "cold-a/scan.asm").read_text(encoding="utf-8")
    reject(lambda: require_decoded(bytes([control[0] ^ 1]) + control[1:], control_asm), "address differ at byte 0x0")
    reject(lambda: require_decoded(control[:-4], control_asm), "incomplete KERNEL disassembly")
    blocked_fix = reject(lambda: require_image(FAULT_IMAGE), "device route suspended")
    cluster_hash = digest((orig / "cold-a/cluster.bin").read_bytes())
    blocked_cluster = reject(lambda: require_image(cluster_hash), "device route suspended")
    lowering = {}
    for option, operands in (("O0", "r2, r1"), ("O2", "r5, r6")):
        def asm_lines(mode):
            return (evidence / "vec7-incident" / f"lowering-{mode}-{option}.s").read_text(encoding="utf-8").splitlines()
        exact = asm_lines("exact")
        contrast = asm_lines("signed-control")
        delta = [(line + 1, a.strip(), b.strip()) for line, (a, b) in
                 enumerate(zip(exact, contrast, strict=True)) if a != b]
        index, emitted, signed = delta[0]
        need(len(delta) == 1 and (emitted, signed) == (f"fix2float_u.rz {operands}", f"fix2float {operands}"),
             f"isolated compiler lowering {option}")
        lowering[option] = dict(assembly_line=index, exact=emitted, signed_ir_contrast=signed)

    deep = []
    for label, route in (("mx7vecp", "vec"), ("mx7vecsd", "scalar")):
        original = json.loads((evidence / label / "receipt.json").read_bytes())
        row, = [row for item in original["cases"] if item["request"]["id"] == f"vec7-deep-{route}-pd0-order0"
                for row in parsed(item["stdout"]) if row["event"] == "vec7_round"]
        deep.append(dict(first_mismatch=row["first_mismatch"], actual_sha256=row["actual_sha256"],
                         expected_sha256=row["expected_sha256"]))
    need(deep[0] == deep[1] and deep[0]["first_mismatch"] == 16755, "preexisting scalar and SIMD results")
    toolchain = {Path(member["path"]).name: member["sha256"] for member in receipt["first"]["sdk"]
                 if "/xtdk/" in member["path"]}
    for name in ("clang-10", "lld", "xpu-crt.xpu", "xpu-kernel.t"):
        for arm in ("a", "b"):
            log = (fix / f"build-{arm}.log").read_text(encoding="utf-8")
            need(re.search(rf"^{toolchain[name]}  /.*\b{re.escape(name)}$", log, re.M), f"toolchain identity {arm}/{name}")
    return dict(fault_receipt_sha256=digest(receipt_raw), fault_snapshot_sha256=digest(fault_raw), toolchain=toolchain,
                actual_task=dict(pd=0, cluster=0, token=TOKEN, entry=ENTRY, queue=5, session=2077,
                                 code_address=address.decode(), registered_bytes=int(size, 16),
                                 parameters=args, reason="UND_INSTRUCTION", fault_pc=None),
                preexisting_scalar_and_vec=deep[0], cold_builds=images,
                deep_stimulus=dict(source_sha256=fixture_pin, input_sha256=begin["input_sha256"],
                                   expected_hmax_exponent=-103, lane_zero_ieee_bits="0x00000001"),
                undecodable_word=dict(image_offset=OFFSET, little_endian_bytes=WORD.hex()),
                lowering=lowering,
                gate=dict(fix=blocked_fix, cluster=blocked_cluster))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.work), indent=2))


if __name__ == "__main__":
    main()
