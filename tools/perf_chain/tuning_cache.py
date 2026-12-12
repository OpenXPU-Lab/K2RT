"""Build and query an exact-context shortlist from qualified resident projection samples."""

from argparse import ArgumentParser
import json
from pathlib import Path

from analyze import IDENTITY, check, sha
from matrix_audit import summarize


CACHE_SCHEMA = "k2rt-qualified-projection-cache/v1"
PROTOCOL = "resident-host-launch-wait-rotating-warm-rounds/v1"
MAX_TERMS = 1 << 29
LAYOUTS = {
    "base": "group32-tile128-q8_0",
    "lane": "group32-tile128-block4-col32-row32-q8_0",
    "narrow": "group16-tile128-block4-col32-row16-q8_0",
    "narrow_il": "group16-tile128-block4-col32-row16-q8_0",
    "interleave": "group32-tile128-block4-col32-row32-q8_0",
    "bfcode": "group32-tile128-block4-col32-row32-bfcode-q8_0",
    "bf_il": "group32-tile128-block4-col32-row32-bfcode-q8_0",
}


def key_digest(context):
    return sha(json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def dominates(left, right):
    """Require no worse resident bytes and no slower in any aligned warm round."""
    lbytes, rbytes = left["weight_payload_B"], right["weight_payload_B"]
    timings = list(zip(left["samples_ns"], right["samples_ns"], strict=True))
    return lbytes <= rbytes and all(a <= b for a, b in timings) and (lbytes < rbytes or any(a < b for a, b in timings))


def frontier(results):
    check(results, "empty candidate set")
    return sorted((name for name, value in results.items() if not any(other != name and dominates(item, value)
                   for other, item in results.items())), key=lambda name: (results[name]["median_ns"], results[name]["weight_payload_B"], name))


def context_for(receipt, recorded, measured):
    argv = recorded["request"]["argv"]
    check(argv[1:4] == ["-B", "-m", "examples.kl1_v04.pointwise_matrix"], "unrecognized qualification runner")
    n, k, t = measured["shape"]
    check([int(v) for v in argv[6:9]] == [n, k, t] and n*k*t <= MAX_TERMS, "case shape is outside admitted work budget")
    rounds = int(argv[9])
    check(all(len(row["samples_ns"]) == rounds for row in measured["results"].values()), "warm round count changed")
    check(recorded["delta"] == [measured["sample_count"], 0], "analyst must rebind counters for a different PD")
    manifest = receipt["files"]
    phase = "decode" if t == 1 else "prefill"
    admitted = dict(item.split("=", 1) for item in argv[10:])
    check(set(admitted) == measured["results"].keys(), "measured image set differs from admitted image set")
    images = {}
    for label, review in admitted.items():
        arm_a, arm_b = ("final-a", "final-b") if label == "base" else ("cold-a", "cold-b")
        check(review == manifest[f"{label}/review.json"], "review hash differs from launch admission")
        image = manifest[f"{label}/{arm_a}/{phase}.bin"]
        check(image == manifest[f"{label}/{arm_b}/{phase}.bin"], "independent image rebuild differs")
        images[label] = dict(image_sha256=image, review_sha256=review, layout=LAYOUTS[label], clusters=4, cores=16,
                             abi=("ptr", "ptr", "ptr", "u32", "u32", "u32", "u32"))
    live = receipt["first"]
    hardware = {field: live[field] for field in IDENTITY}
    check(all(value is not None and value != "" for value in hardware.values()), "incomplete qualification hardware identity")
    return dict(hardware=hardware, protection_domain=0, images=images, shape=dict(n=n, k=k, tokens=t, output_pitch=n),
                precision=dict(weight="q8_0", activation="f32", output="f32", arithmetic="ordered-f32-multiply-add"),
                protocol=PROTOCOL, arms_resident=True, scope="standalone-synthetic-projection",
                warm_rounds=rounds, budget=dict(max_terms_per_launch=MAX_TERMS, launches_per_sample=1),
                fixture_expected_sha256=measured["expected_output_sha256"],
                runner_sha256=manifest["src/examples/kl1_v04/pointwise_matrix.py"],
                provider_sha256=manifest["lib/libk2rt-v04-native.so"])


def qualify(path):
    summary = summarize(path)
    raw = path.read_bytes()
    check(sha(raw) == summary["receipt_sha256"], "receipt changed during qualification")
    receipt = json.loads(raw)
    entries = {}
    for recorded, measured in zip(receipt["cases"], summary["cases"], strict=True):
        context = context_for(receipt, recorded, measured)
        fingerprint = key_digest(context)
        check(fingerprint not in entries, "duplicate qualification context")
        results = measured["results"]
        ordered = frontier(results)
        entries[fingerprint] = dict(context=context, measured=results, shortlist=ordered,
                                    eliminated={name: [peer for peer, stats in results.items() if peer != name and dominates(stats, value)]
                                                for name, value in results.items() if name not in ordered},
                                    evidence=dict(tag=path.parent.name, case=measured["case"],
                                                  receipt_sha256=summary["receipt_sha256"], stdout_sha256=recorded["stdout_sha256"],
                                                  exact_fixture_words_per_launch=measured["verified_fp32_words_per_launch"]))
    return dict(schema=CACHE_SCHEMA, entries=entries)


def select(cache, context, *, max_weight_payload_bytes):
    """Return a shortlist for a fresh measurement or None on any unmatched context."""
    check(cache["schema"] == CACHE_SCHEMA, "unsupported tuning cache schema")
    check(type(max_weight_payload_bytes) is int and max_weight_payload_bytes > 0, "invalid resident weight budget")
    entry = cache["entries"].get(key_digest(context))
    if entry is None or key_digest(entry["context"]) != key_digest(context):
        return None
    measured = entry["measured"]
    ordered = [name for name in frontier(measured) if measured[name]["weight_payload_B"] <= max_weight_payload_bytes]
    if not ordered:
        return None
    return dict(preferred=ordered[0], retest_order=ordered, evidence=entry["evidence"],
                max_weight_payload_bytes=max_weight_payload_bytes)


def main():
    parser = ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    build = cmds.add_parser("qualify")
    build.add_argument("receipt", type=Path)
    build.add_argument("--json", type=Path, required=True)
    lookup = cmds.add_parser("select")
    lookup.add_argument("cache", type=Path)
    lookup.add_argument("context", type=Path)
    lookup.add_argument("--max-weight-payload-bytes", required=True, type=int)
    args = parser.parse_args()
    if args.command == "qualify":
        result = qualify(args.receipt)
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        result = select(json.loads(args.cache.read_bytes()), json.loads(args.context.read_bytes()),
                        max_weight_payload_bytes=args.max_weight_payload_bytes)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return int(result is None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
