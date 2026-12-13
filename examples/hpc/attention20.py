# SPDX-License-Identifier: Apache-2.0
"""Run a reviewed attention graph, verify linked bytes and record same-owner pairs."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from struct import unpack_from
from time import perf_counter_ns

from compiler.portfolio import Limits, check
from compiler.v04 import attention20 as attn
from compiler.v04.commands import View
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_d32_many.contract import expand
from tensor.kl1_hpc_split import contract as d32
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, poison_body, read_guarded
from tensor.kl1_hpc_split128 import contract as d128
from tensor.kl1_paged13.contract import PAGE, fingerprint


# Qualified v0.4 native images from the same stock-driver/SDK family. The
# research timing ledger used the first. Mainline's graph replay uses the second.
NATIVE_PINS = frozenset({"e4e4f5f7d63aef83858d729a346fea2846990e9ea63da971d17b88ac316d1cc2",
                         "ba24b0217dcc8d7c808194e68cfdb19761a1818417936ed1f62b9a2c44f1c09c"})
XRE_PIN = "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0"
COUNTS = dict(launch_attempts=2, launches=2, waits=1, h2d_bytes=0, d2h_bytes=0, copy_bytes=0,
              code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)


def hash_bytes(blob):
    return sha256(blob).hexdigest()


def check_host(grant, native, xre, sysroot=Path("/sys")):
    before = hash_bytes(native.read_bytes())
    check(before in NATIVE_PINS and hash_bytes(xre.read_bytes()) == XRE_PIN, "attention provider or XRE identity")
    check(grant["pd"] == grant["ordinal"] and grant["model"] == 0, "attention native grant")
    address = grant["pci"]
    bdf = f"{address >> 16:04x}:{address >> 8 & 255:02x}:{address >> 3 & 31:02x}.{address & 7}"
    card = sysroot / "bus/pci/devices" / bdf
    check((card / "vendor").read_text().strip() == "0x1d22" and (card / "device").read_text().strip() == "0x3684"
          and (card / "driver").resolve(strict=True).name == "kunlun"
          and (sysroot / "module/kunlun/srcversion").read_text().strip() == "8CF75387174F7A3E77321BC", "attention hardware identity")
    return before


@dataclass(frozen=True)
class Resident:
    native: Native
    request: attn.Request
    body: tuple[View, ...]
    guarded: tuple[View, ...]

    @staticmethod
    def storage(pd, request, *, first_slot=0, arms=None):
        check(type(pd) is int and pd in (0, 1) and type(first_slot) is int and first_slot >= 0, "attention allocation owner or slot")
        choices = request.arms if arms is None else arms
        scratch = max(request.scratch_bytes(arm) for arm in choices)
        spans = (*request.shape.spans[:-1], scratch, request.shape.spans[-1])
        guarded = tuple(View(pd, n, 0, size + 2 * len(GUARD)) for n, size in enumerate(spans, first_slot))
        views = tuple(View(v.owner, v.allocation, len(GUARD), size) for v, size in zip(guarded, spans, strict=True))
        return views, guarded

    @classmethod
    def allocate(cls, native, pd, request, *, budget, first_slot=0, arms=None):
        views, guarded = cls.storage(pd, request, first_slot=first_slot, arms=arms)
        check(not any((view.owner, view.allocation) in native.extents for view in guarded), "attention slot already allocated")
        existing = sum(size for (owner, _), size in native.extents.items() if owner == pd)
        check(type(budget) is int and existing + sum(view.size for view in guarded) <= budget, "attention allocation budget")
        for view, region in zip(views, guarded, strict=True):
            native.allocate(view.owner, view.allocation, region.size)
            native.upload(region, GUARD + b"\xa5" * view.size + GUARD)
        return cls(native, request, views, guarded)

    def upload(self, payloads):
        check(tuple(map(len, payloads)) == self.request.shape.spans[:-1], "attention input extents")
        prefixes = unpack_from(f"<{self.request.shape.queries}I", payloads[-1])
        check(prefixes == self.request.visible, "attention metadata prefix differs from the selected workload")
        for view, raw in zip(self.body[:4], payloads, strict=True):
            self.native.upload(view, raw)

    def poison(self):
        for view in self.guarded[4:]:
            poison_body(self.native, view)

    def output(self, prepared):
        self.native.execute(prepared.commands)
        return read_guarded(self.native, self.guarded[-1])


def torch_forward(resident, prepared, q, k, v, metadata):
    """Eager PyTorch inference adapter for the reviewed public page format."""
    request = resident.request
    shape = request.shape
    check(isinstance(prepared, attn.Prepared) and prepared.request == request, "prepared PyTorch attention request or contract differs")
    pd = resident.body[0].owner
    expected_chain = attn.lower(pd, request, prepared.arm, resident.body, resident.native.extents)

    def abi(command):
        kernel = command.kernel
        return (command.owner, command.arguments, kernel.symbol, kernel.signature, kernel.kinds, kernel.cluster_count,
                kernel.core_count, kernel.capabilities, kernel.pointer_alignment)

    check(len(prepared.commands) == len(expected_chain) and prepared.commands[-1] == expected_chain[-1]
          and all(abi(got) == abi(want) for got, want in zip(prepared.commands[:-1], expected_chain[:-1], strict=True)),
          "attention prepared graph differs from the PyTorch buffer ABI")
    import torch
    expected = ((shape.queries, attn.SLOTS, request.width),
                (shape.kv_heads, shape.pool, PAGE, request.width),
                (shape.kv_heads, shape.pool, PAGE, request.width), (shape.spans[3] // 4,))
    args = (q, k, v, metadata)
    for tensor, dims, dtype in zip(args, expected, (torch.float32,) * 3 + (torch.int32,), strict=True):
        check(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and tensor.layout == torch.strided
              and tensor.dtype == dtype and tuple(tensor.shape) == dims and tensor.is_contiguous()
              and not tensor.requires_grad, "attention needs contiguous CPU inference tensors in the page ABI")
    resident.upload(tuple(tensor.numpy().tobytes() for tensor in args))
    raw = resident.output(prepared)
    return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(expected[0])


def fixture(case, captures=None):
    if case in d128.CAPTURES:
        shape, visible, payloads, reference = d128.fixture(case, captures)
        request = attn.Request(attn.ORDERED128, shape.scalars, tuple(visible))
        return request, payloads, reference, lambda data: d128.compare(shape, reference, data)
    binding, payloads, reference = d32.fixture(case)
    request = attn.Request(attn.ORDERED32, binding.shape.scalars, tuple(binding.lengths))
    return request, payloads, reference, lambda data: d32.compare_full(binding, reference, data)


def qualify(args, request, payloads, reference):
    blob = args.proof.read_bytes()
    check(hash_bytes(blob) == args.proof_sha256, "linked attention proof digest")
    proof = json.loads(blob)
    check(proof["schema"] == 1, "linked attention proof schema")
    if request.width == 128:
        source_dir = Path(attn.dot.__file__).parent
        sources = {name: hash_bytes((source_dir / f"{name}.xpu").read_bytes()) for name in ("dot", "merge")}
        check(proof["sources"] == sources and proof["rejected"]["dot"] == 34 and proof["rejected"]["merge"] == 18,
              "linked D128 source and rejection evidence")
        record, = (row for row in proof["cases"] if row["case"] == args.case and tuple(row["shape"]) == request.geometry)
        check(record["shift"] == attn.dot.geometry(request.geometry)[1], "D128 linked split count")
        expected = {a: record for a in args.arms}
        images = {**proof["images"], "tile": proof["tile"], "old-merge": proof["original_merge"]}
    else:
        from tensor.kl1_hpc_d32_many.contract import source_digest

        check(proof["source_sha256"] == source_digest() and proof["rejected"] == {"split": 36, "merge": 18},
              "linked D32 source and rejection evidence")
        record, = (row for row in proof["cases"] if row["case"] == args.case and tuple(row["scalars"]) == request.geometry)
        check(record["baseline_shift"] == 4, "D32 linked split count")
        expected = {"A": record["old"], "B": record["candidates"]["4"], "D": record["candidates"]["6"]}
        images = {**proof["images"], **{f"old-{name}": value for name, value in proof["original"].items()}}
    check(fingerprint(payloads) == tuple(record["input_sha256"]) and hash_bytes(reference) == record["reference_sha256"],
          "attention linked input and FP64 reference identity")
    for arm in args.arms:
        selected = arm_request(request, arm)
        for label, _, pin in attn.images_for(selected, arm):
            check(images[label]["bin"] == pin and hash_bytes((args.images / f"{label}.bin").read_bytes()) == pin,
                  "attention image differs from linked proof")
    return expected


def arm_request(request, arm):
    if request.width == 32 and arm == "D":
        # The CLI requests this through --arms; the public planner never
        # migrates a split16 request to split64.
        return attn.Request(attn.SPLIT64_32, request.geometry, request.visible)
    return request


def choices(portfolio, pd, request, views, capacities, budget, arms):
    selected, requested = {}, {}
    for arm in arms:
        need = arm_request(request, arm)
        limits = Limits(attn.HARDWARE, attn.CAPS, frozenset({need.contract}), (budget, budget))
        requested[arm] = portfolio.select(pd, need, views, capacities, limits, arm=arm)
        if need.contract not in selected:
            selected[need.contract] = portfolio.select(pd, need, views, capacities, limits).record()
    return selected, requested


def retire(native):
    if native.session:
        check(native.close() == 0 and not native.session, "attention owner retirement")


def run(args):
    request, payloads, reference, compare = fixture(args.case, args.captures)
    allowed = "AD" if request.width == 128 else "ABD"
    check(args.arms and len(set(args.arms)) == len(args.arms) and all(a in allowed for a in args.arms), "attention evidence arms")
    check(not args.torch or len(args.arms) == 1 and not args.pairs, "PyTorch validation is one untimed graph")
    proof = qualify(args, request, payloads, reference)
    portfolio = attn.Portfolio(args.evidence)
    report = dict(event="attention20_pass", pd=args.pd, case=args.case, visible=request.visible, geometry=request.geometry,
                  input_sha256=fingerprint(payloads), reference_sha256=hash_bytes(reference), proof_sha256=args.proof_sha256,
                  mode=MODE if not args.torch else "untimed PyTorch inference", trials=[])
    setup = arm_request(request, max(args.arms, key=lambda a: arm_request(request, a).scratch_bytes(a)))
    views, guarded = Resident.storage(args.pd, setup)
    capacities = {(view.owner, view.allocation): view.size for view in guarded}
    report["selected"], plans = choices(portfolio, args.pd, request, views, capacities, args.budget, args.arms)
    if args.preflight:
        print(json.dumps({**report, "event": "attention20_preflight"}))
        return

    grant, = (g for g in json.loads(args.grants.read_bytes()) if g["pd"] == args.pd)
    report["provider_sha256"] = check_host(grant, args.native, args.xre)
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    args.out.mkdir()
    native = Native(args.native, replay=True, sdnn=False)
    from examples.kl1_v04.run import verify_xdnn_mapping

    verify_xdnn_mapping(XRE_PIN, "libxpurt.so")
    report["mapped_xre_sha256"] = XRE_PIN
    try:
        native.open([grant])
        resident = Resident.allocate(native, args.pd, setup, budget=args.budget)
        resident.upload(payloads)
        chains = {arm: attn.prepare(native, plan, args.images, arm_request(request, arm)) for arm, plan in plans.items()}
        report["plans"] = {arm: plan.record() for arm, plan in plans.items()}
        for i in range(args.pairs + 1):
            order = args.arms if i == 0 or i % 2 else args.arms[::-1]
            for arm in order:
                resident.poison()
                before = native.report()
                started = perf_counter_ns()
                if args.torch:
                    actual = run_torch(resident, chains[arm], payloads)
                else:
                    native.execute(chains[arm].commands)
                duration = perf_counter_ns() - started
                after = native.report()
                counters = counter_delta(before, after)
                expected_counts = dict(COUNTS)
                if args.torch:
                    expected_counts.update(h2d_bytes=sum(map(len, payloads)), d2h_bytes=resident.guarded[-1].size)
                check(all(counters[name] == count for name, count in expected_counts.items())
                      and not any(after[name] for name in BUSY), "attention device counter or queue retirement mismatch")
                raw_s, raw_y = (read_guarded(native, view) for view in resident.guarded[-2:])
                if args.torch:
                    check(actual == raw_y, "PyTorch output differs from device bytes")
                size = arm_request(request, arm).scratch_bytes(arm)
                states = raw_s[:size]
                check(raw_s[size:] == b"\xa5" * (len(raw_s) - size), "attention wrote past selected scratch extent")
                hashes = dict(scratch=hash_bytes(states), output=hash_bytes(raw_y))
                check(all(h == proof[arm][name + "_sha256"] for name, h in hashes.items()), "linked attention bytes differ")
                if request.width == 32 and arm == "B":
                    check(hash_bytes(expand(request.shape, 4, states)) == proof["A"]["scratch_sha256"], "expanded D32 state differs")
                for name, value in (("scratch", states), ("output", raw_y)):
                    (args.out / f"round-{i:03}-{arm}-{name}.bin").write_bytes(value)
                report["trials"].append(dict(round=i, arm=arm, order=order, elapsed_ns=None if args.torch else duration,
                                             counters=counters, sha256=hashes, accuracy=compare(raw_y)))
        check(all(read_guarded(native, view) == data for view, data in zip(resident.guarded[:4], payloads, strict=True)),
              "attention input changed")
    except BaseException as original:
        try:
            retire(native)
        except Exception as teardown:
            raise original from teardown
        raise
    else:
        retire(native)
    if args.pairs:
        report["warm_median_ns"] = {arm: median(t["elapsed_ns"] for t in report["trials"] if t["round"] and t["arm"] == arm)
                                    for arm in args.arms}
        control = args.arms[0]
        ratios = {order: {a: [] for a in args.arms[1:]} for order in (args.arms, args.arms[::-1])}
        for start in range(len(args.arms), len(report["trials"]), len(args.arms)):
            trial = report["trials"][start:start + len(args.arms)]
            times = {row["arm"]: row["elapsed_ns"] for row in trial}
            for alternative in args.arms[1:]:
                ratios[trial[0]["order"]][alternative].append(times[control] / times[alternative])
        report["paired_medians_by_order"] = {order: {arm: median(values) for arm, values in arms.items()}
                                               for order, arms in ratios.items()}
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "trials"}, allow_nan=False))


def run_torch(resident, chain, payloads):
    import torch

    shape, width = resident.request.shape, resident.request.width
    q, k, v = (torch.frombuffer(bytearray(blob), dtype=torch.float32) for blob in payloads[:3])
    meta = torch.frombuffer(bytearray(payloads[3]), dtype=torch.int32)
    page_shape = (shape.kv_heads, shape.pool, PAGE, width)
    return torch_forward(resident, chain, q.reshape(shape.queries, attn.SLOTS, width), k.reshape(page_shape),
                         v.reshape(page_shape), meta).numpy().tobytes()


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("native", "xre", "grants", "images", "proof", "evidence", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--case", choices=(*d128.CAPTURES, *(case[0] for case in attn.D32.values())), required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--pairs", type=int, choices=(0, 4, 24), default=0)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--torch", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
