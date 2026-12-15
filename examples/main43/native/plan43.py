"""Generate the two MAIN43 owner plans from the pinned MAIN42 plan."""
from pathlib import Path
import re, hashlib

import argparse
import importlib.util

MAIN41 = Path(__file__).resolve().parents[2] / "main41/native"
SPEC = importlib.util.spec_from_file_location("main42_stage", MAIN41 / "stage_main42.py")
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--main41-assets", type=Path,
                        help="validate and stage the existing pinned image and constant assets")
    args = parser.parse_args()
    devices = {"schema": "k2rt.main41.devices.v1", "devices": [
        {"pd": pd, "ordinal": pd, "pci": 256, "model": 0} for pd in range(2)]}
    base, extension = stage.select(devices, [])
    contract = (stage.main41.verify_assets(args.main41_assets) if args.main41_assets
                else stage.main41.parse((MAIN41 / "kernels.json").read_bytes()))
    raw_plan, _ = stage.generate(base, extension, contract)
    if hashlib.sha256(raw_plan).hexdigest() != "f8cdd2718d48fe13b2d8cdcf3d7510bdcb6e2701f8333e516fc1ec914d8e527f":
        parser.error("MAIN42 source plan differs from tested MAIN43 input")
    args.out.mkdir()
    render(raw_plan.decode(), args.out)
    if args.main41_assets:
        assets = stage.verify_base(args.main41_assets, contract)
        folder = args.out / "assets"
        folder.mkdir()
        for name, contents in sorted(assets.items()):
            (folder / name).write_bytes(contents)

def render(source, root):
    layer_pattern = re.compile(r"^\{(\d+),([01]),\{\{.*$", re.M)
    weight_pattern = re.compile(r'(\d+)ULL,115343360ULL,\d+ULL,\d+ULL,"([0-9a-f]{64})"')
    layers = list(layer_pattern.finditer(source))
    assert len(layers) == 17 and sum(int(m[2]) == 0 for m in layers) == 6

    for name in ("slim", "full"):
        full = name == "full"
        pools = []
        output = source.replace("Generated MAIN41 deployment constants", "Generated MAIN43 deployment constants")
        for index, match in enumerate(layers):
            inputs = list(weight_pattern.finditer(match[0]))
            assert len(inputs) == 3
            raw = 115343360
            gu = 1196032 * 256 if full else 2 * raw
            down = 598016 * 256 if full else raw
            offsets = (0, gu // 2, gu)
            replacements = []
            for original, offset in zip(inputs, offsets):
                assert offset % 256 == 0
                replacements.append(f'{original[1]}ULL,{raw}ULL,{index}ULL,{offset}ULL,"{original[2]}"')
            fields = iter(replacements)
            output = output.replace(match[0], weight_pattern.sub(lambda _: next(fields), match[0]))
            assert (gu + down) % (2 << 20) == 0
            pools.append(f"{{{index},{match[2]},{gu + down}ULL}},")
        # One general workspace per PD. Slim additionally holds an 8-expert WSD cache per layer.
        for pd in range(2):
            count = sum(int(m[2]) == pd for m in layers)
            wsd = 8 * (1196032 + 598016)
            size = (17880832 - wsd if full else 17880832 + count * wsd)
            size = (size + (2 << 20) - 1) // (2 << 20) * (2 << 20)
            if full and pd == 1:
                # Place workspace in the tail of aperture 0 before the tenth bank.
                size = (3968 - 9 * 438) << 20
                pools.insert(15,f"{{18,1,{size}ULL}},")
            else:
                pools.append(f"{{{17+pd},{pd},{size}ULL}},")
        offsets = [128 << 20, 128 << 20]
        for spec in pools:
            _, pd, size = map(int,re.findall(r"\d+",spec))
            assert offsets[pd] >> 32 == (offsets[pd]+size-1) >> 32
            offsets[pd]+=size
        assert max(offsets) < 8192 << 20
        output = re.sub(r"constexpr Pool pools\[\]=\{.*?\n\};", "constexpr Pool pools[]={\n" + "\n".join(pools) + "\n};", output, count=1, flags=re.S)
        output = re.sub(r"constexpr std::array<Weight,829> other=\{\{.*?\n\}\};", "constexpr std::array<Weight,0> other{};", output, count=1, flags=re.S)
        output = output.replace("constexpr unsigned workspace[]={31,35};", "constexpr unsigned workspace[]={17,18};\n"
                                f"constexpr bool resident_wsd={'true' if full else 'false'};")
        path = root / name / "plan.inc"
        path.parent.mkdir(exist_ok=True)
        path.write_text(output, newline="\n")


if __name__ == "__main__":
    main()
