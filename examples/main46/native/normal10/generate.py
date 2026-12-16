# SPDX-License-Identifier: Apache-2.0
"""Convert the frozen public B GDN descriptors to the resident normal10 plan."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

FILES = {
    "gdn46_data.inc": "976d8baf5d52f8015cabb4b0edf9d88945146a165d95d489b0bbcfc3f9bede8a",
    "images.json": "495fd0d204015fc86051ecbae8746fc276f999bf575be1290367bc1099257f2e",
    "gdn_weights.inc": "fd5770717ada10609826ad44189887e7e98b994adc73ce48b7ba273347bd16b4",
}
W5 = ["w5enc", "w5mac", "w5fold"]
RETIRED = set(W5)
HERE = Path(__file__).resolve().parent
OPERATORS = HERE.parents[1] / "operators" / "w13_radix4"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decode(line):
    return json.loads(line.rstrip(",").replace("{", "[").replace("}", "]"))


def cpp(values):
    return json.dumps(values, separators=(",", ":")).replace("[", "{").replace("]", "}")


def section(source, name):
    return re.search(r"^constexpr [^\n]* " + re.escape(name)
                     + r"\[[^\n]*=\{\n(.*?)^\};", source, re.M | re.S)[1]


def array(source, name):
    return [decode(row) for row in section(source, name).splitlines()]


def status(source, idx):
    return decode(re.search(r"^constexpr uint8_t s" + str(idx)
                            + r"\[\]=(\{[^\n]*\});$", source, re.M)[1])


def layout(regions):
    offsets = [0, 0, 0]
    result = []
    for name, arena, _, size in regions:
        result.append([name, arena, offsets[arena]+256, size])
        offsets[arena] = (offsets[arena]+size+512+255) & ~255
    return result, offsets


def append_array(lines, declaration, rows):
    lines.extend((declaration+"={", *(cpp(row)+"," for row in rows), "};"))


def normal_projection(front):
    k, n = (2048, 12288) if front else (4096, 2048)
    x, q, sums, gain, w, m, y = (
        ("x", "q", "sums", "gain", "r4fw", "r4fm_normal10", "qkvz") if front else
        ("mid", "bq4", "bsums4", "bgain4", "r4bw", "r4bm_normal10", "y"))
    sizes = dict(zip((x, q, sums, gain, w, m, y),
                     (4*k, 4*k+1024, 4*k, 64, k*n, 36*n*(k//256), 4*n), strict=True))
    stages = [
        ("d46enc" if front else "encode", (x, q, sums, gain)),
        ("r4front" if front else "r4back", (y, w, q, m, sums, gain)),
    ]
    commands = [(role, [[1, name, 0, sizes[name]] for name in keys]) for role, keys in stages]
    regions = [[name, 0 if name in (w, m) else 2, 0, size]
               for name, size in sizes.items() if name not in (x, y)]
    return commands, regions, (w, m)


def frozen_input(path, expected):
    data = path.read_bytes()
    canonical = data.replace(b"\r\n", b"\n")
    require(any(hashlib.sha256(x).hexdigest() == expected for x in (data, canonical)),
            "unexpected inputs: "+str(path))
    return canonical.decode()


def convert(old, out, operators):
    sources = {name: frozen_input(old / name, digest) for name, digest in FILES.items()}
    source = sources["gdn46_data.inc"]
    manifest = json.loads(sources["images.json"])
    role_source = json.loads(frozen_input(
        operators / "roles.json", "03fa91fca70a1dc0a98a04697f1138e00e7b579476fc0449f066d4dc3a2daaf9"))
    evidence = json.loads(frozen_input(
        operators / "evidence.json", "c426aaad968912dfcbb6f731f94226e1f820e9b3352ee36d6df93fbb4d1c261b"))
    matrix = {}
    for item in evidence["matrices"]:
        require(item["role"] not in matrix, "duplicate matrix")
        matrix[item["role"]] = item

    old_images = manifest["images"]
    images = {m["role"]: m for m in old_images if m["role"] not in RETIRED}
    for target, role in (("d46enc", "d46enc"), ("encode", "out4encode"),
                         ("r4front", "qkvz"), ("r4back", "out")):
        m = role_source[role]
        item = dict(role=target, symbol=m["entry"], loader_sha256=m["loader_sha256"],
                    loader_bytes=m["loader_bytes"], raw_sha256=m["image_sha256"],
                    raw_bytes=m["image_bytes"], pc=m["pc"], engine=m["engine"],
                    clusters=m["grid"][0], cores=m["grid"][1], kinds=[1]*len(m["arguments"]))
        require(item["pc"] == 0, "entry PC")
        if target in images:
            require(all(images[target][k] == v for k, v in item.items()), "encoder identity")
        else:
            cold = evidence["cold_builds"][role]["admission"]
            require(all(cold[key] == m[key] for key in cold), "SDNN cold build identity")
            images[target] = dict(item, elf_sha256=m["elf_sha256"])
    names = sorted(images)

    lines = ["// Generated from the qualified public B descriptors and Dense14 normal10 ABI."]
    shapes = []
    old_weights = {}
    for row in sources["gdn_weights.inc"].splitlines()[1:]:
        il, name, path, size, sha = decode(row.replace("ULL", ""))
        require((il, name) not in old_weights, "duplicate B weight")
        old_weights[il, name] = path, size, sha

    for idx in range(10):
        front, back = re.search(r'^\{"([^"]+)","([^"]+)",r'+str(idx)+r',', source, re.M).groups()
        original = array(source, f"r{idx}")
        require(layout(original)[0] == original, "B region layout")
        per_parity = []
        removed = set()
        inserts = []
        matrix_keys = {}
        statuses = [original[i][0] for i in status(source, idx)]
        for parity in (0, 1):
            stages = []
            for image, nargs, args in array(source, f"c{idx}_{parity}"):
                require(len(args) == nargs, "B arity")
                role = old_images[image]["role"]
                stages.append((role, [[kind, original[i][0] if kind == 1 else i, off, size]
                                      for kind, i, off, size in args]))
            for first, fmt, excluded, side in (
                (True, front, {"x", "qkvz"}, "qkvz"), (False, back, {"mid", "y"}, "out")):
                if fmt != "Q5_K":
                    continue
                start = 0 if first else len(stages)-3
                replaced = stages[start:start+3]
                require([role for role, _ in replaced] == W5, "unexpected B Q5_K path")
                commands, regions, keys = normal_projection(first)
                stages[start:start+3] = commands
                if parity == 0:
                    removed.update(arg[1] for _, args in replaced for arg in args
                                   if arg[0] == 1 and arg[1] not in excluded)
                    inserts.extend(regions)
                    matrix_keys[side] = keys
            per_parity.append(stages)
        regions, capacity = layout([r for r in original if r[0] not in removed]+inserts)
        region = {r[0]: (i, r[3]) for i, r in enumerate(regions)}
        require(len(region) == len(regions) and capacity[1] == layout(original)[1][1],
                "region uniqueness/state capacity")
        require([r for r in original if r[1] == 1] == [r for r in regions if r[1] == 1],
                "state region offsets")
        append_array(lines, f"constexpr Region r{idx}[]", regions)
        lines.append(f"constexpr uint8_t s{idx}[]="+cpp([region[x][0] for x in statuses])+";")
        for parity, stages in enumerate(per_parity):
            rows = []
            for role, args in stages:
                require([a[0] for a in args] == images[role]["kinds"], "argument kinds "+role)
                for kind, name, off, size in args:
                    if kind == 1:
                        require(size > 0 and off+size <= region[name][1], "region span "+name)
                rows.append([names.index(role), len(args),
                             [[kind, region[name][0] if kind == 1 else name, off, size]
                              for kind, name, off, size in args]])
            append_array(lines, f"constexpr Command c{idx}_{parity}[]", rows)
        shapes.append(((front, back), capacity, per_parity[0], regions, matrix_keys))

    lines.extend(("constexpr Shape shapes[]={", *section(source, "shapes").splitlines(), "};"))
    layers, weights = [], []
    caps = [[0, 0, 0], [0, 0, 0]]
    pd_roles = [set(), set()]
    counts = [Counter(), Counter()]
    used_matrices = set()
    for il, pd, idx, _ in array(source, "layers"):
        fmt, capacity, stages, regions, matrix_keys = shapes[idx]
        base = caps[pd][:2]+[0]
        original_layer = next(r for r in manifest["layers"] if r["layer"] == il)
        require(original_layer["pd"] == pd and original_layer["shape"] == list(fmt)
                and original_layer["base"][1:] == base[1:], "layer state/PD")
        original_layer["base"] = base
        layers.append([il, pd, idx, base])
        caps[pd] = [base[0]+capacity[0], base[1]+capacity[1], max(caps[pd][2],capacity[2])]
        pd_roles[pd].update(role for role, _ in stages)
        counts[pd].update({"layers": 1, "launches": len(stages), "waits": 1,
                           "front": int("qkvz" in matrix_keys), "back": int("out" in matrix_keys)})
        bound = {}
        for side, keys in matrix_keys.items():
            matrix_role = f"{side}-l{il:02d}"
            used_matrices.add(matrix_role)
            for key, field in zip(keys, ("digits", "normal10"), strict=True):
                bound[key] = matrix[matrix_role][field]
        for name, arena, _, size in sorted(regions):
            if arena != 0:
                continue
            if name in bound:
                path, sha = f"gdn/weights/l{il:02d}/{name}.bin", bound[name]
            else:
                path, previous_size, sha = old_weights[il, name]
                require(size == previous_size, "unchanged weight size")
            require(re.fullmatch("[0-9a-f]{64}", sha), "weight digest")
            weights.append(cpp([il, name, path, size, sha]).replace(f",{size},", f",{size}ULL,")+",")
    require(used_matrices == set(matrix), "matrix coverage")
    require([sum(c[key] for c in counts) for key in ("layers", "front", "back")] ==
            [30, 14, 16], "qualified Q5_K coverage")
    require([caps[pd][1] for pd in (0, 1)] == [r[1] for r in manifest["arena_bytes"]], "state pool")
    append_array(lines, "constexpr Layer layers[]", layers)
    append_array(lines, "constexpr Image images[]", [
        [key, m["symbol"], m["loader_sha256"], m["loader_bytes"], m["clusters"], m["cores"],
         int(m["engine"] == "sdnn"), len(m["kinds"]), m["kinds"]]
        for key in names for m in [images[key]]])
    append_array(lines, "constexpr uint64_t capacities[2][3]", caps)
    manifest.update(arena_bytes=caps, images=[images[k] for k in names],
                    image_roles_by_pd=[sorted(x) for x in pd_roles])
    out.mkdir()
    for name, contents in {
        "gdn46_data.inc": "\n".join(lines)+"\n",
        "gdn_weights.inc": "// Generated normal10 and unchanged public B bindings.\n"+"\n".join(weights)+"\n",
        "images.json": json.dumps(manifest, indent=2, sort_keys=True)+"\n",
    }.items():
        (out / name).write_text(contents, encoding="utf8", newline="\n")
    print(json.dumps(dict(arena_bytes=caps, image_count=len(names),
                          handles_by_pd=[len(x) for x in pd_roles], counts=counts), sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: generate.py OLD_GDN_DIR NEW_DIR")
    convert(Path(sys.argv[1]), Path(sys.argv[2]), OPERATORS)
