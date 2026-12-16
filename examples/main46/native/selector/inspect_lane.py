# SPDX-License-Identifier: Apache-2.0
"""Read the generated KL1 GDN tables used to build the 302-command owner."""
import hashlib
import json
from pathlib import Path
import re
import sys


def expect(ok):
    if not ok:
        raise ValueError("unrecognized lane table")


def read_plan(raw):
    text = raw.decode("ascii").replace("\r\n", "\n")

    def entries(name):
        found = re.findall(r"constexpr \w+ " + re.escape(name) + r"=\{\n([^;]+?)\n\};", text)
        expect(len(found) == 1)
        return [line for line in found[0].splitlines() if line]

    def parse(row):
        expect(row.startswith("{") and row.endswith("},"))
        return json.loads(row[:-1].replace("{", "[").replace("}", "]"))

    sizes = list(map(parse, entries("capacities[2][3]")))
    images = list(map(parse, entries("images[]")))
    expect(len(images) == 19 and len(sizes) == 2)
    programs = {}
    for role, symbol, pin, size, clusters, cores, sd, n, kinds in images:
        expect(role not in programs and len(kinds) == n and 0 < n <= 17)
        expect(re.fullmatch("[a-f0-9]{64}", pin) and size > 0 and size % 64 == 0)
        programs[role] = dict(symbol=symbol, sha256=pin, bytes=size, grid=[clusters, cores],
                              engine="sdnn" if sd else "cl")
    shapes = []
    for i, line in enumerate(entries("shapes[]")):
        match = re.match(r'^\{"(\w+)","(\w+)",r(\d+),', line)
        expect(match and int(match[3]) == i)
        paths = []
        for parity in (0, 1):
            commands = list(map(parse, entries(f"c{i}_{parity}[]")))
            path = []
            for image, n, args in commands:
                expect(0 <= image < len(images) and n == len(args) == images[image][-2])
                expect([arg[0] for arg in args] == images[image][-1])
                path.append(images[image][0])
            paths.append(path)
        expect(paths[0] == paths[1])
        shapes.append(([match[1], match[2]], paths[0]))
    layers = []
    for layer, pd, index, offsets in map(parse, entries("layers[]")):
        expect(0 <= index < len(shapes) and pd == int(layer >= 22))
        shape, commands = shapes[index]
        layers.append(dict(layer=layer, pd=pd, base=offsets, shape=shape, commands=commands))
    expect([x["layer"] for x in layers] == [i for i in range(40) if i % 4 != 3])
    expect(sum(len(x["commands"]) for x in layers) == 302)
    return dict(layers=layers, arena_bytes=sizes, programs=programs,
                table_sha256=hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(read_plan(Path(sys.argv[1]).read_bytes()), indent=2, sort_keys=True))
