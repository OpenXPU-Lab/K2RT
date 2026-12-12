"""Bind independently reviewed SIMD images and rewrite resident Q8_0 projections."""

from dataclasses import replace
import json

from compiler.v04.commands import Operation, Signature
from compiler.v04.q8_panel import rewrite

from .harness import checked, require


def load_images(directory, digest, kernels, *, contract=None):
    from tools.kl1.extract_image import image

    review = json.loads(checked(directory / "review.json", digest))
    schema = "k2rt-v04-kl1-q8-simd-review/v2"
    if contract is not None:
        schema = contract.SCHEMA
        require(review["layout"] == contract.LAYOUT, "unexpected weight packing")
    require(review["schema"] == schema and review["device_execution"] is False,
            "unknown SIMD v2 review format")
    require((review["clusters"], review["cores"]) == (4, 16), "unexpected reviewed launch geometry")
    result = {}
    for phase in ("decode", "prefill"):
        spec = review["kernels"][phase]
        kernel = kernels[phase]
        require(spec["symbol"] == kernel.symbol and spec["pc"] == 0 and spec["words"] == 10
                and 0 < spec["stack_frame_bytes"] < 16256, "ABI disagrees with admitted SIMD v2 image")
        names = ("final-a", "final-b") if contract is None else ("cold-a", "cold-b")
        files = {arm: directory / arm for arm in names}
        validated = []
        for arm, build in files.items():
            pins = spec["sha256"] if arm == names[0] else spec["rebuilt_sha256"]
            payload = checked(build / f"{phase}.bin", pins["bin"])
            elf = checked(build / f"{phase}.elf", pins["elf"])
            require(payload == image(elf) and len(payload) == spec["payload_bytes"], "SIMD v2 payload/ELF binding differs")
            validated.append(payload)
        require(validated[0] == validated[1], "independent SIMD v2 payload builds differ")
        result[kernel.symbol] = (dict(sha256=spec["sha256"]["bin"], elf_sha256=spec["sha256"]["elf"],
                                      pc=0, payload_bytes=spec["payload_bytes"]), validated[0])
    return result


def resident_projection_plan(steps, capacities, raw_signature, eligible, specialize, compile_ops, *, layout="group32-tile128-q8_0"):
    """Preserve layer boundaries when one dense projection expands into bounded launches."""
    packed_signature = Signature(raw_signature.operation, raw_signature.types,
                                 (layout, *raw_signature.layout[1:]))
    operations, capacities, packing = rewrite(tuple(step.operations for step in steps), capacities,
                                               raw_signature, packed_signature, lambda _: True, eligible)
    planned = []
    for step, operations in zip(steps, operations, strict=True):
        expanded, layers = [], {}
        for index, operation in enumerate(operations):
            if isinstance(operation, Operation) and operation.signature == packed_signature:
                expanded.extend(specialize(operation))
            else:
                expanded.append(operation)
            if index in step.layers:
                layers[len(expanded) - 1] = step.layers[index]
        expanded = tuple(expanded)
        planned.append(replace(step, operations=expanded, commands=compile_ops(expanded, capacities), layers=layers))
    require(bool(packing), "no compatible resident Q8_0 projections selected for SIMD v2")
    return tuple(planned), capacities, packing
