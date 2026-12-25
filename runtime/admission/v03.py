"""Offline, fail-closed custody audit for the MiniCPM5 v0.3 KL1 plans and target images."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from tools.kl1.extract_image import image
from tensor.readband.v02.fixtures import read_gguf_tensors


MODEL = "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078"
MODEL_B = 2679710688
FAULT = "65ed3db541a577aa4369df7f613e8a9771502745f4d80e1da027263284df1360"
TOOLCHAIN = {
    "archive": "ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a",
    "clang-10": "fe2fa82e0cde40432908f01dc3ed61c00bbafd719813c714572c19a0c5d83670",
    "xpu-crt.xpu": "ddb9cd0aece220ab409fa431c0db3d5c4b07e1dd4f3477b3d959939eccfa40a3",
    "xpu-kernel.t": "68d36de836c48c671e28709dcef6c282c2455af7628277cece4b89dfdfd4c58e",
    "lld": "ac4d96e5b1ebcac1a5c0f6f8ee8f0b0047d2653907aa6b776d3dc81057b15680",
    "llvm-objdump": "b0feb87a4613b689dddc6d01a71fae00256ae9edbfc248b6cdbc57892712391c",
    "cluster_memory.h": "2e8f33cb51e6fbc56d916412b91fbc3b70974ebe497396138932b380895bcd9a",
}
OP_ABI = {
    "rms": (3, 1), "add": (3, 1), "silu_mul": (3, 1), "rope_q": (3, 1),
    "rope_k_append": (4, 2), "cache_append": (3, 2), "attention_scores": (3, 2),
    "causal_softmax": (2, 2), "attention_values": (3, 2),
}
QUANT_ABI = {name: (3, 3) for name in ("embed_q8", "gemv_q8", "gemm_q8")}
PRIMARY = OP_ABI | QUANT_ABI
EXTRAS = {name: (3, 3) for name in ("gemv_q4", "gemm_q4", "gemv_q8_full", "gemm_q8_full")}
FAMILIES = {"ops": (OP_ABI, ("contract.h", "ops.xpu")),
            "quant": (QUANT_ABI | EXTRAS, ("contract.h", "embedding.xpu", "projection.xpu"))}
WORD = re.compile(r"^[ \t]*([0-9a-f]+):[ \t]+((?:[0-9a-f]{2}[ \t]+){4})(\w+)[ \t]*([^\r\n]*)$", re.M)
HEX = re.compile(r"[a-f0-9]{64}")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def unique(pairs):
    d = {}
    for k, v in pairs:
        need(k not in d, f"duplicate JSON key {k}")
        d[k] = v
    return d


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def integer(value, minimum=0, maximum=2**32 - 1):
    need(type(value) is int and minimum <= value <= maximum, f"invalid integer {value!r}")
    return value


def u32(text):
    need(re.fullmatch(r"0|[1-9][0-9]{0,9}", text), f"invalid u32 {text!r}")
    return integer(int(text))


def align(value):
    return (value + 63) & ~63


def image_identity(code, inherited):
    key = digest(code)
    need(key != FAULT and (len(code) < 1752 or digest(code[:1752]) != FAULT),
         "retired R3 payload (raw or transport-padded)")
    need(key not in inherited["images"] and key not in inherited["blocked_unknown"],
         "frozen or blocked pre-v0.3 image identity")
    need(0 < len(code) <= 16384 and len(code) % 4 == 0, "invalid image extent")
    return key


def read_build_log(path):
    text = path.read_text(encoding="ascii")
    need(text.splitlines()[0] == "/pkg: OK", f"{path}: unconfirmed toolchain archive")
    return {name: hexdigest for hexdigest, name in re.findall(r"^([a-f0-9]{64})  (\S+)$", text, re.M)}


def audit_image(name, abi, blobs, inherited, filename):
    code, listing, ir = blobs["bin"], blobs["asm"].decode("ascii"), blobs["ll"].decode("ascii")
    image_identity(code, inherited)
    need(image(blobs["elf"]) == code and code[:4] == bytes.fromhex("040000f0"), f"{name}: ELF entry")
    need("RELOCATION RECORDS" not in blobs["sections"].decode("ascii"), f"{name}: relocation")
    function = "k2rt_v03_" + name
    need("<unknown>" not in listing and f"00000004 {function}:" in listing, f"{name}: unknown word or symbol")
    words = WORD.findall(listing)
    need([int(row[0], 16) for row in words] == list(range(0, len(code), 4)) and
         b"".join(bytes.fromhex(row[1]) for row in words) == code, f"{name}: disassembly bytes")
    ops = Counter(row[2] for row in words)
    frames = [int(row[3].rsplit("-", 1)[1]) for row in words
              if row[2] == "addi" and row[3].startswith("sp, sp, -")]
    need(len(frames) == 1 and 0 < frames[0] < 16256, f"{name}: unsafe local frame")
    need(not any(op.startswith(("dma", "xfence", "call", "jal", "jr", "k_unpack", "madd", "fma"))
                 for op in ops), f"{name}: unaudited call/DMA/FP instruction")
    read_count = ops["l_gm2lm"]
    write_count = ops["s_lm2gm"]
    need(read_count and write_count and ops["cfg_haddr"] == ops["mfence"] == read_count + write_count,
         f"{name}: DMA instruction count")
    sites = []
    for i, row in enumerate(words):
        if row[2] in ("l_gm2lm", "s_lm2gm"):
            before = max((j for j in range(i) if words[j][2] == "cfg_haddr"), default=-1)
            after = next((j for j in range(i+1, min(i+13, len(words))) if words[j][2] == "mfence"), -1)
            need(0 <= before < i < after and i - before <= 12
                 and not any(words[j][2].startswith(("b", "j", "ret")) for j in range(before+1, i))
                 and all(words[j][2] in {"add", "addi", "and", "andi", "or", "ori", "setlt", "setgt",
                                         "sll", "slli", "srl", "srli", "sub"} for j in range(i+1, after)),
                 f"{name}: DMA address/fence site")
            sites.append([row[2], int(words[before][0], 16), int(row[0], 16), int(words[after][0], 16)])
    need(len({site[1] for site in sites}) == len(sites), f"{name}: duplicated address setup")

    pointers, scalars = abi
    pointer_types = ["float"] * pointers
    if name in QUANT_ABI or name in EXTRAS:
        pointer_types[0] = "i8"
    if name == "embed_q8":
        pointer_types[1] = "i32"
    signature = re.search(rf"define dso_local xpu_kernel void @{function}\((.*)\) local_", ir)
    need(signature and ir.count("xpu_kernel void @") == 1, f"{name}: target entry")
    arguments = signature[1].split(", ")
    need(len(arguments) == pointers + scalars and
         all(arg.startswith(kind + " addrspace(1)* ") for arg, kind in zip(arguments, pointer_types)) and
         all(arg.startswith("i32 ") for arg in arguments[pointers:]), f"{name}: argument types")
    need(f'source_filename = "{filename}"' in ir and 'target triple = "xpu-baidu-none-gnu"' in ir
         and "p1:64:64" in ir and "@llvm.xpu.core_id()" in ir
         and all(f"@llvm.xpu.load_param(i32 {i})" in ir for i in (0, 2))
         and not re.search(r"f(add|mul|cmp) (fast|contract)|@llvm\.(fmuladd|fma)", ir),
         f"{name}: lowering source, ABI or FP")
    return {"entry": function, "slot_types": [f"pointer64:{kind}" for kind in pointer_types] + ["u32"] * scalars,
            "arg_words": 2 * pointers + scalars, "pc": 0, "symbol_offset": 4, "raw_bytes": len(code),
            "transport_bytes": align(len(code)), "stack_frame_bytes": frames[0], "instructions": len(words),
            "mnemonics": dict(ops), "outside_historical_mnemonic_corpus": sorted(
                set(ops) - set(inherited["historical_mnemonics"])), "synchronous_dma_sites": sites,
            "hashes": {ext: digest(value) for ext, value in blobs.items()},
            "active_workers": 64 if name.endswith("_full") else 16,
            "route": "graph" if name in PRIMARY else "candidate-only"}


def audit_images(root, inherited):
    result = {}
    for family, (entries, filenames) in FAMILIES.items():
        path = root / "evidence" / family
        directory = "tensor/kl1_" + family
        sources = [f"{directory}/{name}" for name in (*filenames, "build.sh")]
        source_hashes = {name: sha(root / "src" / name) for name in sources}
        logs = [read_build_log(path / run / "build.log") for run in ("build-a", "build-b")]
        for log in logs:
            for name, expected in TOOLCHAIN.items():
                if name not in {"archive", "cluster_memory.h"}:
                    need([val for key, val in log.items() if key.endswith("/bin/" + name)] == [expected],
                         f"{family}: XTDK tool substitution")
            need(all(log.get(key) == value for key, value in source_hashes.items()), f"{family}: source drift")
        headers = [load(path / run / "xtdk-read-contract.json") for run in ("build-a", "build-b")]
        need(headers[0] == headers[1] and headers[0]["sha256"] == TOOLCHAIN["cluster_memory.h"]
             and headers[0]["synchronous_helper_configures_high_address_and_fences"], f"{family}: DMA contract")
        for name, abi in entries.items():
            blobs = {}
            for typ in ("elf", "bin", "asm", "ll", "sections"):
                artifact = f"{name}.{typ}"
                a, b = [(path / run / artifact).read_bytes() for run in ("build-a", "build-b")]
                need(a == b and all(log.get("/out/" + artifact) == digest(a) for log in logs),
                     f"{artifact}: independent rebuild or build log drift")
                blobs[typ] = a
            xpu = f"{directory}/" + ("ops.xpu" if family == "ops" else
                                     "embedding.xpu" if name == "embed_q8" else "projection.xpu")
            item = audit_image(name, abi, blobs, inherited, xpu)
            item.update(source=xpu, source_hashes=source_hashes, build_family=family)
            result[name] = item
    return result


@dataclass(frozen=True)
class View:
    bank: int
    offset: int
    size: int

    @classmethod
    def parse(cls, text):
        fields = text.split(":")
        need(len(fields) == 4 and fields[0] == "P", f"invalid pointer {text}")
        return cls(*(u32(i) for i in fields[1:]))

    def verify(self, arena):
        need(0 <= self.bank < 4 and self.offset % 64 == 0 and self.size > 0 and
             self.offset + self.size <= arena[self.bank], f"out-of-arena pointer {self}")

    def overlaps(self, other):
        return self.bank == other.bank and self.offset < other.offset + other.size and +            other.offset < self.offset + self.size


def ordered_model(t, p, last):
    mode = "gemv_q8" if t == 1 else "gemm_q8"
    yield "embed_q8", ("token_embd.weight", "token_ids"), "embedding", (130560, 2048, t)
    hidden = "embedding"
    for n in range(42):
        layer = f"layer{n}."
        w = f"blk.{n}."
        suffixes = (
            "ln", "q", "k", "v", "qr", "k_cache", "v_cache", "scores", "prob", "vattn", "proj", "res",
            "ff", "gate", "up", "glu", "down", "output")
        ln, q, k, v, qr, kc, vc, scores, prob, vattn, proj, res, ff, gate, up, glu, down, out = (
            layer + s for s in suffixes)
        yield "rms", (hidden, w + "attn_norm.weight"), ln, (t,)
        for name, size, dest in (("q", 2048, q), ("k", 256, k), ("v", 256, v)):
            yield mode, (w + f"attn_{name}.weight", ln), dest, (size, 2048, t)
        yield "rope_q", (q, "@rope"), qr, (t,)
        yield "rope_k_append", (kc, k, "@rope"), kc, (t, p)
        yield "cache_append", (vc, v), vc, (t, p)
        yield "attention_scores", (qr, kc), scores, (t, p)
        yield "causal_softmax", (scores,), prob, (t, p)
        yield "attention_values", (prob, vc), vattn, (t, p)
        yield mode, (w + "attn_output.weight", vattn), proj, (2048, 2048, t)
        yield "add", (hidden, proj), res, (t,)
        yield "rms", (res, w + "ffn_norm.weight"), ff, (t,)
        yield mode, (w + "ffn_gate.weight", ff), gate, (6144, 2048, t)
        yield mode, (w + "ffn_up.weight", ff), up, (6144, 2048, t)
        yield "silu_mul", (gate, up), glu, (t,)
        yield mode, (w + "ffn_down.weight", glu), down, (2048, 6144, t)
        yield "add", (res, down), out, (t,)
        hidden = out
    yield "rms", (hidden, "output_norm.weight"), "normal", (t,)
    yield "gemv_q8" if last else mode, ("output.weight", "normal"), "logits", (130560, 2048, 1 if last else t)


def spans(entry, shape):
    if entry in QUANT_ABI:
        n, k, t = shape
        embed = entry == "embed_q8"
        return n * k // 32 * 34, align(4 * t) if embed else 4 * t * k, 4 * t * (k if embed else n)
    t = shape[0]
    p = shape[1] if len(shape) == 2 else 0
    h, kv, rope = 8192 * t, 1024 * t, 512 * t
    state, scores = 1024 * (p + t), 16 * t * align(4 * (p + t))
    return {
        "rms": (h, 8192, h), "add": (h, h, h), "silu_mul": (3*h, 3*h, 3*h), "rope_q": (h, rope, h),
        "rope_k_append": (state, kv, rope, state), "cache_append": (state, kv, state),
        "attention_scores": (h, state, scores), "causal_softmax": (scores, scores),
        "attention_values": (scores, state, h),
    }[entry]


def validate_step(lines, step, arenas, weights, seen_caches, capacity, images, last, explain):
    t, p = step["symbols"]["T"], step["symbols"]["P"]
    integer(t, 1, 28)
    need(integer(p) + t <= capacity, "KV capacity exhausted")
    if last:
        need(t > 1, "last-only marker reserved for multirow prefill")
    need(lines and lines.pop(0) == ["K2RT-V03-PLAN", "1"], "plan version")
    for pd, banks in enumerate(arenas):
        for bank, size in enumerate(banks):
            if size:
                need(lines and lines.pop(0) == ["A", str(pd), str(bank), str(size)], "arena does not match manifest")
    need(len(step["io"]) == 2, "wrong number of IO domains")
    views = [dict(group) for group in weights]
    cache_names = set()
    for pd, group in enumerate(step["io"]):
        for name, fields in group.items():
            need(type(fields) is list and len(fields) == 3 and all(type(x) is int for x in fields), "invalid IO")
            v = View(*fields)
            v.verify(arenas[pd])
            if re.fullmatch(r"layer([0-9]|[1-3][0-9]|4[01])\.[kv]_cache", name):
                need(v.bank == 1 and v.size == (p + t) * 1024 and v.offset + capacity * 1024 <= arenas[pd][1],
                     "KV state span/lifetime")
                need(name not in cache_names, "duplicate cache owner")
                cache_names.add(name)
                if p:
                    need(seen_caches.get(name) == (pd, v.offset, p), "committed cache continuity")
            else:
                need(name in {"@rope", "token_ids", "logits"} and v.bank == 3, "unrecognized public input")
            need(all(not v.overlaps(old) for old in views[pd].values()), "overlapping public regions")
            views[pd][name] = v
    need(len(cache_names) == 84, "channel or layer cache missing")
    for pd in range(2):
        ranges = sorted(v.offset for v in views[pd].values() if v.bank == 1)
        need(all(b - a >= capacity * 1024 for a, b in zip(ranges, ranges[1:])), "overlapping KV reservations")

    expected = list(ordered_model(t, p, last))
    future = Counter(name for _, names, _, _ in expected for name in names)
    counts, roster, cuts, boundaries, used_weights = Counter(), set(), [], {}, set()
    pd_prev, prev_output = None, None
    idx = 0
    for row_index, row in enumerate(lines):
        if row[0] == "C":
            need(len(row) == 8 and row_index + 1 < len(lines) and lines[row_index + 1][0] == "K",
                 "unexpected inter-PD transfer record")
            src, sb, so, dst, db, do, size = map(u32, row[1:])
            need({src, dst} == {0, 1} and src == pd_prev and sb == db == 2 and size == 8192*t and
                 lines[row_index + 1][1] == str(dst), "cross-PD transfer route or span")
            need(prev_output and re.fullmatch(r"layer\d+\.output", prev_output) and
                 views[src].get(prev_output) == View(sb, so, size) and prev_output not in views[dst],
                 "cross-PD value identity")
            target = View(db, do, size)
            target.verify(arenas[dst])
            need(all(not target.overlaps(v) for n, v in views[dst].items() if future[n]), "cross-PD live overlap")
            views[dst][prev_output] = target
            cuts.append({"source": src, "destination": dst, "root": prev_output, "logical_bytes": size})
            pd_prev = dst
            continue
        need(row[0] == "K" and len(row) >= 4 and idx < len(expected), "unknown or surplus command")
        entry, reads, dest, scalars = expected[idx]
        idx += 1
        pd = integer(u32(row[1]), 0, 1)
        need(pd_prev in (None, pd), "PD switch without copy")
        pd_prev, prev_output = pd, dest
        need(row[2] == images[entry]["entry"] and images[entry]["route"] == "graph", "stage/entry mismatch")
        ptrs, scalar_count = PRIMARY[entry]
        need(len(row) == 3 + ptrs + scalar_count and row[3 + ptrs:] == [f"U:{v}" for v in scalars],
             "argument shape, scalar width or ordering")
        actual = [View.parse(r) for r in row[3:3 + ptrs]]
        for value, size in zip(actual, spans(entry, scalars)):
            value.verify(arenas[pd])
            need(value.size == size, f"incorrect logical span for {entry}")
        for i, name in enumerate(reads):
            need(name in views[pd], f"missing producer or incorrect PD for {name}")
            ref = views[pd][name]
            if last and dest == "logits" and name == "normal":
                ref = View(ref.bank, ref.offset + 8192*(t - 1), 8192)
            need(ref == actual[i], f"misbound {name} at launch {idx}")
            future[name] -= 1
            if ref.bank == 0:
                used_weights.add((pd, name))
        v = actual[-1]
        append = entry in {"rope_k_append", "cache_append"}
        if append or dest == "logits":
            need(v == views[pd].get(dest), "state/output placement mismatch")
        else:
            need(v.bank == 2 and dest not in views[pd], "invalid scratch output target")
        need(all(not v.overlaps(x) for x in actual[int(append):-1]), "input-output alias")
        need(all(not v.overlaps(old) for n, old in views[pd].items() if future[n] and n != dest),
             "overwrite of a scratch value before its final use")
        views[pd][dest] = v
        if append:
            seen_caches[dest] = (pd, v.offset, p + t)
        if re.fullmatch(r"layer\d+\.output", dest):
            boundaries[str(row_index)] = int(dest[5:].split(".")[0])
        counts[entry] += 1
        roster.add((pd, entry))
    need(idx == len(expected) and not any(future.values()) and counts == step["launch_counts"], "launch coverage")
    need(step["covered"] == 675 and sum(step["graph_counts"].values()) == 675
         and step["graph_counts"].get("qkv_group") == 42 and HEX.fullmatch(step["graph_plan"]), "graph coverage")
    need(used_weights == {(pd, name) for pd, group in enumerate(weights) for name in group}, "unused weight binding")
    need(boundaries == step["layers"], "layer boundary disagreement")
    need(cuts == step["handoffs"] and len(cuts) == explain and len({pd for pd, _ in roster}) == explain + 1,
         "copy and stage count mismatch")
    result = [{"pd": pd, "entry": images[n]["entry"], "arg_words": images[n]["arg_words"],
               "payload_sha256": images[n]["hashes"]["bin"]} for pd, n in sorted(roster)]
    return {"T": t, "P": p, "launches": idx, "copies": cuts, "image_bindings": result}


def verify_checkpoint(path):
    need(path.stat().st_size == MODEL_B, "unexpected GGUF file size")
    identity = sha256()
    with path.open("rb") as ckpt:
        for chunk in iter(lambda: ckpt.read(8 << 20), b""):
            identity.update(chunk)
        need(identity.hexdigest() == MODEL, "unexpected GGUF file identity")
        ckpt.seek(0)
        base, tensors = read_gguf_tensors(ckpt)
    records = {}
    for name, (shape, kind, relative) in tensors.items():
        if kind == 8:
            k, n = shape
            need(k % 32 == 0, "unsupported Q8_0 checkpoint block axis")
            size = k * n // 32 * 34
        else:
            need(kind == 0 and shape == [2048], "unsupported dense checkpoint shape")
            size = 4 * shape[0]
        records[name] = (base + relative, size)
    return records


def validate_plan(path, images, expected_domains, tensors):
    manifest = load(path / "plan.json")
    need(manifest["schema"] == "k2rt.kl1.offline.v03" and manifest["device_enabled"] is False
         and manifest["weights_sha256"] == MODEL, "incompatible physical or model contract")
    placement = manifest["placement"]
    capacity = integer(placement["kv_tokens"], 1, 131072)
    reserve = integer(placement["reserve_per_active_pd"])
    arenas = manifest["arenas"]
    need(len(arenas) == len(placement["budgets"]) == 2, "invalid arena count")
    for banks, budget in zip(arenas, placement["budgets"]):
        need(len(banks) == 4 and all(integer(size) % 64 == 0 for size in banks), "invalid arena extent")
        need(not any(banks) or sum(banks) + reserve <= integer(budget, 1), "PD budget exceeded")
    need(sum(bool(sum(bank)) for bank in arenas) == expected_domains, "unexpected physical stage count")
    need(placement["partition"][0] == expected_domains, "placement stage count mismatch")
    weights = [{}, {}]
    gguf_ranges = []
    need(set(manifest["weights"]) == set(tensors), "GGUF tensor inventory differs")
    for name, item in manifest["weights"].items():
        size = integer(item["nbytes"], 1)
        file_off = integer(item["file_offset"], 0, MODEL_B)
        need(file_off % 32 == 0 and file_off + size <= MODEL_B, "GGUF tensor bytes outside checkpoint")
        need(tensors[name] == (file_off, size), f"wrong GGUF source range for {name}")
        gguf_ranges.append((file_off, file_off + size))
        ((pd, extent),) = item["destinations"]
        pd = integer(pd, 0, 1)
        view = View(*(integer(x) for x in extent))
        view.verify(arenas[pd])
        need(view.bank == 0 and view.size == size and all(not view.overlaps(r) for r in weights[pd].values()),
             "constant memory overlap or shape")
        weights[pd][name] = view
    gguf_ranges.sort()
    need(len(gguf_ranges) == 381 and all(a[1] <= b[0] for a, b in zip(gguf_ranges, gguf_ranges[1:])),
         "missing or overlapping GGUF tensor extent")
    records, p, committed = [], 0, {}
    for i, step in enumerate(manifest["steps"]):
        filename = f"step-{i:02}.tsv"
        need(step["file"] == filename and step["symbols"] == {"T": 28 if i == 0 else 1, "P": p},
             "sequence shape or past discontinuity")
        raw = (path / filename).read_bytes()
        need(digest(raw) == step["sha256"] and raw.endswith(b"\n") and len(raw) < 16 << 20, "step identity")
        last = placement.get("last_logits_only") is True and i == 0
        item = validate_step([line.split("\t") for line in raw.decode("ascii").splitlines()], step, arenas,
                             weights, committed, capacity, images, last, expected_domains-1)
        records.append(dict(item, file=filename, sha256=digest(raw), graph_plan=step["graph_plan"]))
        p += item["T"]
    need(len(records) == 6, "fixture step count")
    return {"descriptor_sha256": sha(path / "plan.json"), "stages": expected_domains, "steps": records}


def collect(root, include_last, checkpoint):
    inherited = load(root / "src/runtime/admission/isa_profiles.json")
    images = audit_images(root, inherited)
    modes = {"graph": 2, "single": 1}
    if include_last:
        modes["last"] = 2
    tensors = verify_checkpoint(checkpoint)
    plans = {name: validate_plan(root / "evidence" / name, images, domains, tensors) for name, domains in modes.items()}
    catalog_path = root / "evidence/runtime/images.json"
    catalog = load(catalog_path)
    need(catalog["schema"] == "k2rt.kl1.offline.v03.images" and catalog["device_enabled"] is False
         and set(catalog["entries"]) == {"k2rt_v03_" + name for name in PRIMARY}, "unexpected runtime catalog")
    for name in PRIMARY:
        record = images[name]
        item = catalog["entries"][record["entry"]]
        hashes = record["hashes"]
        need(item["path"] == f"../{record['build_family']}/build-a/{name}.bin" and
             item["sha256"] == hashes["bin"] and item["pc"] == record["pc"] and
             item["payload_bytes"] == record["raw_bytes"] and
             item["elf_a_sha256"] == item["elf_b_sha256"] == hashes["elf"], "catalog/compiled image mismatch")
    sources = (
        "compiler/v03/lower.py", "compiler/v03/compile_model.py", "backends/kl1/v03/plan.c",
        "backends/kl1/v03/execute.c", "backends/kl1/v03/v03.h", "backends/kl1/v03/native.py",
        "backends/kl1/v03/images.h", "runtime/admission/v03.py", "tensor/readband/v02/fixtures.py",
        "tools/kl1/build_kernel.sh", "tools/kl1/extract_image.py", "runtime/admission/isa_profiles.json",
    )
    dispatch = (root / "src/backends/kl1/v03/plan.c").read_text(encoding="ascii")
    symbols = [(k, int(p), int(s)) for k, p, s in re.findall(r"\]\s*=\s*ENTRY\((\w+),(\d+),(\d+)\)", dispatch)]
    need(len(symbols) == len(PRIMARY) and {k: (p, s) for k, p, s in symbols} == PRIMARY
         and "{\"k2rt_v03_\" #name,p,s,2*p+s}" in dispatch, "runtime binding ABI differs")
    image_header = (root / "src/backends/kl1/v03/images.h").read_text(encoding="ascii")
    compiled_policy = re.findall(r'\[K2RT_V03_(\w+)\]=\{(\d+),"([a-f0-9]{64})"\}', image_header)
    need(len(compiled_policy) == len(PRIMARY) and
         {name.lower(): (int(size), pin) for name, size, pin in compiled_policy} ==
         {name: (images[name]["raw_bytes"], images[name]["hashes"]["bin"]) for name in PRIMARY},
         "compiled image allowlist differs")
    return {"schema": "k2rt.kl1.v03.offline-bundle/v1", "device_authorized": False,
            "physical_pd_identities": None, "launch_geometry": [4, 16], "weights_sha256": MODEL,
            "toolchain": TOOLCHAIN, "retired_sha256": FAULT, "images": images, "plans": plans,
            "runtime_catalog_sha256": sha(catalog_path),
            "sources": {name: sha(root / "src" / name) for name in sources}}


def negative_controls(root, raw_manifest, capture):
    inherited = load(root / "src/runtime/admission/isa_profiles.json")
    receipt = json.loads(raw_manifest)
    images = receipt["images"]
    plan_root = root / "evidence/graph"
    manifest = load(plan_root / "plan.json")
    step = manifest["steps"][0]
    rows = [line.split("\t") for line in (plan_root / step["file"]).read_text(encoding="ascii").splitlines()]
    weights = [{}, {}]
    for name, item in manifest["weights"].items():
        ((pd, extent),) = item["destinations"]
        weights[pd][name] = View(*extent)

    def check(rows, local_step=step):
        return validate_step(rows, local_step, manifest["arenas"], weights, {},
                             manifest["placement"]["kv_tokens"], images, False, 1)

    rejected = {}

    def reject(name, callback):
        try:
            callback()
        except ValueError as error:
            rejected[name] = str(error)
        else:
            raise AssertionError(f"negative control unexpectedly succeeded: {name}")

    commands = [i for i, r in enumerate(rows) if r[0] == "K"]
    q = commands[2]
    checks = {
        "scalar_wrong_N": (q, 6, "U:256"),
        "wrong_PD": (q, 1, "1"),
        "unreviewed_entry": (q, 2, "k2rt_v03_gemm_q8_full"),
        "same_size_wrong_W": (q, 3, rows[commands[11]][3]),
        "out_of_arena": (q, 4, "P:2:4294967232:229376"),
        "live_aliased_input": (q, 5, rows[q][4]),
        "pointer_scalar_swapped": (q, 4, rows[q][7]),
        "wrong_copy_destination": (next(i for i, r in enumerate(rows) if r[0] == "C"), 4, "0"),
    }
    for name, (i, j, value) in checks.items():
        changed = deepcopy(rows)
        changed[i][j] = value
        reject(name, lambda: check(changed))

    path = root / "evidence/quant/build-a"
    q8 = {t: (path / f"gemv_q8.{t}").read_bytes() for t in ("elf", "bin", "asm", "ll", "sections")}
    for extension, data, label in (
        ("asm", q8["asm"].replace(b"cfg_haddr", b"<unknown>", 1), "unknown_listing_word"),
        ("bin", q8["bin"][:-1] + bytes([q8["bin"][-1] ^ 1]), "wrong_linked_binary"),
        ("ll", q8["ll"].replace(b"i8 addrspace(1)* %0", b"float addrspace(1)* %0", 1), "wrong_address_abi"),
    ):
        q = dict(q8)
        q[extension] = data
        reject(label, lambda: audit_image("gemv_q8", (3, 3), q, inherited, "tensor/kl1_quant/projection.xpu"))
    frozen = deepcopy(inherited)
    frozen["images"][digest(q8["bin"])] = {"test": True}
    reject("frozen_identity_even_with_valid_ELF", lambda: image_identity(q8["bin"], frozen))
    raw_capture = capture.read_bytes()
    need(digest(raw_capture) == "db3bb44e265aba3e19fee3b7f117241d1370556b869368210d52cc7e73bede19",
         "wrong R3 capture")
    item, = (r for r in json.loads(raw_capture)["embedded"] if r["sha256"] == FAULT)
    retired = bytes.fromhex(item["bytes_hex"])
    need(len(retired) == 1752 and digest(retired) == FAULT, "retired fixture identity")
    reject("retired_raw", lambda: image_identity(retired, inherited))
    reject("retired_padded", lambda: image_identity(retired.ljust(align(len(retired)), b"\0"), inherited))
    return {"rejected": rejected, "count": len(rejected), "hardware_submissions": 0}


def bytes_for(receipt):
    return (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="candidate root containing src/ and evidence/")
    p.add_argument("manifest", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", action="store_true", help="write a new offline custody manifest")
    mode.add_argument("--expected-sha256", help="independently held manifest pin for verification")
    p.add_argument("--include-last", action="store_true")
    p.add_argument("--negative-r3-capture", type=Path,
                   help="run contained mutations and raw/padded retirement checks after verification")
    a = p.parse_args()
    if a.collect:
        receipt = bytes_for(collect(a.root, a.include_last, a.checkpoint))
        with a.manifest.open("xb") as f:
            f.write(receipt)
        print(f"OFFLINE ONLY {digest(receipt)}")
    else:
        raw = a.manifest.read_bytes()
        need(HEX.fullmatch(a.expected_sha256) and digest(raw) == a.expected_sha256, "bundle manifest pin mismatch")
        need(raw == bytes_for(collect(a.root, "last" in json.loads(raw)["plans"], a.checkpoint)), "evidence changed")
        print(f"OFFLINE ONLY verified {digest(raw)}")
        if a.negative_r3_capture:
            print(json.dumps(negative_controls(a.root, raw, a.negative_r3_capture), sort_keys=True))


if __name__ == "__main__":
    main()
