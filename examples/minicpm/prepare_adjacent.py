"""Build an opt-in MiniCPM observer overlay from the pinned release archive."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


MEMBER = "repos_k200/vllm-k200/plugin/vllm_k200_offload/"
PINS = {
    "cpufast.py": "f9299bc1edeb50b774008997e796c65f82530bb9d5795072cd0d068246d004f1",
    "cpufast2.py": "d2fb682c719963e787f1a303171039d6e83a016d8f28ff138ff63aabb2fe741a",
}


def replace_unique(source, old, new):
    if source.count(old) != 1:
        raise ValueError("ambiguous release hook location")
    return source.replace(old, new)


def patched(name, source):
    if name == "cpufast.py":
        source = replace_unique(source, "import torch\n", "import torch\nfrom .k2rt_adjacent_capture import invoke_fused\n")
        return replace_unique(source, "_C_FUSED_ADD_RMS(x, residual, c[1], c[2])",
                              "invoke_fused(_C_FUSED_ADD_RMS, x, residual, c[1], c[2])")
    source = replace_unique(source, "import torch\n", "import torch\nfrom .k2rt_adjacent_capture import observe_norm\n")
    source = replace_unique(source, "for layer, lp in plans:", "for layer_index, (layer, lp) in enumerate(plans):")
    old = """                        else:
                            hidden_states, residual = lp[0](hidden_states, residual)
                        hidden_states = lp[1](positions, hidden_states)
"""
    new = """                        elif layer_index == 1 and plans[0][1]:
                            hidden_states, residual = observe_norm(lp[0], hidden_states, residual)
                        else:
                            hidden_states, residual = lp[0](hidden_states, residual)
                        hidden_states = lp[1](positions, hidden_states)
"""
    return replace_unique(source, old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    overlay = {}
    with tarfile.open(args.release, "r:gz") as archive:
        for name, digest in PINS.items():
            original = archive.extractfile(MEMBER + name).read()
            if hashlib.sha256(original).hexdigest() != digest:
                raise ValueError(f"release identity changed for {name}")
            text = patched(name, original.decode("utf-8"))
            compile(text, name, "exec")
            overlay[name] = text.encode("utf-8")
    args.output.mkdir()
    support = Path(__file__).with_name("k2rt_adjacent_capture.py")
    shutil.copyfile(support, args.output / support.name)
    overlay_pins = {support.name: hashlib.sha256(support.read_bytes()).hexdigest()}
    for name, content in overlay.items():
        (args.output / name).write_bytes(content)
        overlay_pins[name] = hashlib.sha256(content).hexdigest()
    with (args.output / "overlay.json").open("x", encoding="ascii") as file:
        json.dump({"release_files": PINS, "overlay_files": overlay_pins}, file, indent=2)


if __name__ == "__main__":
    main()
