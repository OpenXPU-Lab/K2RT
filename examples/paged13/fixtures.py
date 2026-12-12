# SPDX-License-Identifier: Apache-2.0
"""Generate reproducible paged-attention plans for a verified native image."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from tensor.kl1_paged13.contract import IMAGE_SHA256, Shape, fingerprint, input_metadata, make_fixture, oracle


LAYOUTS = {0: "contiguous", 1: "paged"}
MODE = "resident native graph launch + wait host wall time"
TIMED_COUNTS = dict(launch_attempts=1, launches=1, waits=1, h2d_bytes=0, d2h_bytes=0, copy_bytes=0,
                    code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)


@dataclass(frozen=True)
class Workload:
    name: str
    geometry: tuple[int, int, int, int, int]
    visible: tuple[int, ...]
    variant: str
    layouts: tuple[int, ...]
    pairs: int = 0

    @property
    def noop(self):
        return self.name == "reject"


SUITES = {
    "first": (
        Workload("vary", (4, 4, 2, 273, 23), (0, 256, 257, 273), "normal", (0, 1)),
        Workload("poison", (4, 4, 2, 37, 6), (0, 16, 17, 37), "poison", (1, 0)),
        Workload("bad-page", (3, 1, 1, 33, 5), (0, 32, 33), "bad-page", (1,)),
        Workload("bad-length", (17, 1, 1, 1, 2), (0,) * 16 + (1,), "bad-length", (1, 0)),
        Workload("reject", (1, 1, 1, 17, 2), (17,), "normal", (1,)),
    ),
    "long": (
        Workload("k4096", (4, 4, 1, 4096, 269), (0, 4094, 4095, 4096), "normal", (0, 1), 4),
        Workload("tail4099", (4, 2, 2, 4099, 269), (0, 4095, 4097, 4099), "normal", (1, 0), 4),
    ),
    "max": (
        Workload("k16384", (4, 4, 2, 16384, 1055), (0, 4059, 8193, 16384), "normal", (0, 1), 4),
        Workload("tail16381", (2, 1, 1, 16381, 1055), (16, 16381), "stress", (1, 0), 4),
    ),
}
WORKLOADS = {case.name: case for suite in SUITES.values() for case in suite}


def make_reference(case, shape, inputs):
    return b"\xa5" * shape.spans[-1] if case.noop else oracle(shape, inputs)


def schedule(layouts, pairs):
    """Yield first launches, then alternating orders of already resident inputs."""
    yield from ((LAYOUTS[layout], "first", None) for layout in layouts)
    for pair in range(pairs):
        order = layouts[::-1] if pair % 2 else layouts
        yield from ((LAYOUTS[layout], "warm", pair) for layout in order)


def prepare(build, out, suite, *, reverse=False):
    from tensor.kl1_paged13.proof import check, linked, reject_invalid

    image, code, identity = linked(build)
    rejected = reject_invalid(code)
    out.mkdir()
    (out / "paged13.bin").write_bytes(image)
    for case in SUITES[suite]:
        folder = out / case.name
        folder.mkdir()
        layouts = case.layouts[::-1] if reverse else case.layouts
        inputs, references, mappings, linked_outputs = {}, {}, {}, {}
        for layout in layouts:
            name = LAYOUTS[layout]
            shape = Shape(*case.geometry, layout)
            payloads = make_fixture(shape, case.visible, case.variant)
            reference = make_reference(case, shape, payloads)
            inputs[name] = fingerprint(payloads)
            references[name] = sha256(reference).hexdigest()
            lengths, pages = input_metadata(shape, payloads)
            mappings[name] = dict(visible=lengths, pages=pages, spans=shape.spans)
            if layout and shape.logical_pages > 1 and pages == tuple(range(shape.logical_pages)):
                raise ValueError("paged workload did not exercise a scattered mapping")
            if suite == "first" and not case.noop:
                _, metrics = check(code, shape, case.visible, case.variant)
                linked_outputs[name] = metrics["output_sha256"]
            elif case.noop:
                linked_outputs[name] = references[name]
            (folder / (name + "-ref.bin")).write_bytes(reference)
        if len(layouts) == 2 and len(set(references.values())) != 1:
            raise ValueError(f"{case.name}: paired CPU references differ")
        result = dict(workload=case.name, geometry=case.geometry, visible=case.visible,
                      variant=case.variant, layouts=layouts, warm_pairs=case.pairs, noop=case.noop,
                      input_sha256=inputs, reference_sha256=references, mappings=mappings,
                      linked_output_sha256=linked_outputs, image_sha256=IMAGE_SHA256,
                      rejected_in_replay=rejected, decoded_words=identity.decoded_words)
        (folder / "plan.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing independent a/ and b/ KL1 builds")
    parser.add_argument("out", type=Path, help="fresh fixture directory")
    parser.add_argument("--suite", choices=tuple(SUITES), default="first")
    parser.add_argument("--reverse", action="store_true", help="reverse the initial order of each pair")
    args = parser.parse_args()
    prepare(args.build, args.out, args.suite, reverse=args.reverse)


if __name__ == "__main__":
    main()
