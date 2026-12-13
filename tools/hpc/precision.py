# SPDX-License-Identifier: Apache-2.0
"""Recompute the published single-row decode projection comparisons offline."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median

from .evidence import canonical, ishash, require, telemetry


SCHEMA = "k2rt.hpc.precision.v1"
SCOPE = "layer-zero-decode-one-row"
TIMING = "resident-cl-sdnn-terminal-wait"
PROVIDER = "e4e4f5f7d63aef83858d729a346fea2846990e9ea63da971d17b88ac316d1cc2"
SEED, RESAMPLES = 261213, 10000
SIMD, SHORT, W12, SPLIT16, NATIVE, GROUPED = (
    "stream16-simd", "short-w8-k256", "long-w12-d512", "long-w16-d512", "native-a16-w16-d512", "grouped-w8-simd")

IMAGES = {
    "k2rt_hpc_simd_peak": "8d40d0f1a57fed28a53000444b5fb515bd72f90ee29eaad9ef000434c3209722",
    "k2rt_hpc_simd_pack": "df0bab15ac9d7902e36f3ae03affc559c9ff8e90e8f914cbe82ad51d09853b3b",
    "k2rt_stream16_product": "f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1",
    "k2rt_hpc_radix_pack": "33e0c3aeacc2d806d0e68ca8a215cf6e8e5aa352dc05d44be483409d3d22a2df",
    "k2rt_hpc_radix_product": "aa98cf3ac35474ebe65f1a688711bb654d2cadf8afdec8f5ac7092341e10e99a",
    "k2rt_hpc_long_pack_split": "d0b4881e208717a1f38f249160122aa12b51f30d87d5542613d7f7b027bd0187",
    "k2rt_hpc_long_product": "50c4bfeaf79df4be43888c08e1ab7844e276d5dedaef4556fff290fb674a8862",
    "k2rt_hpc_native16_peak": "f553fc3c34a4596feb526cf0bfbc5ecbfb10936d74db1e00f13e4f7a9a99df24",
    "k2rt_hpc_native16_pack": "940e41f1803df095100729d89dd3af56f815367bb6429f7610da957b96834d4e",
    "k2rt_hpc_native16": "d87a900e8c1d85ed177e17bc8a09420e4fcb51889e4b4bebdb9a4665088aac47",
    "k2rt_hpc_m1_grouped_product": "486afbf0533dfc6afb5ef73b44434097de8e38f7a5fd25b8cbc4e5a118d4c7a0",
}
SIMD_STAGES = ("k2rt_hpc_simd_peak", "k2rt_hpc_simd_pack")
LONG_STAGES = ("k2rt_hpc_long_pack_split", "k2rt_hpc_long_product")
STAGES = {
    SIMD: (*SIMD_STAGES, "k2rt_stream16_product"),
    SHORT: ("k2rt_hpc_radix_pack", "k2rt_hpc_radix_product"),
    W12: LONG_STAGES, SPLIT16: LONG_STAGES,
    NATIVE: ("k2rt_hpc_native16_peak", "k2rt_hpc_native16_pack", "k2rt_hpc_native16"),
    GROUPED: (*SIMD_STAGES, "k2rt_hpc_m1_grouped_product"),
}
PROFILES = {"long": (SIMD, SHORT, W12, SPLIT16), "native16": (SIMD, SHORT, W12, NATIVE), "grouped": (W12, NATIVE, GROUPED)}
GEOMETRIES = {
    "q": (2048, 2048, "59e0e5ee496fdb778bdbdfbf79dfcc7c9bf93470a7de40660588327bb3bc3ed6",
          "119cbd429a664564ed566f3f50194d309cdd50bd39c9604835972a783fbe7ffe", "73b4d9dde30e825fb9e5ef5e46e0056ef8ab1b98cf17ac05d7b689582d70da49"),
    "down": (2048, 6144, "f14a9af6e4bb106c423b1d512cf491b0a39e324d3765a372488c90d1d2c40956",
             "2e19c08301a7b232b036481e4baf08badc1049323006f3c4af64f97ebf0d57d9", "e4e10d02e0353a4d69a459e74830594d7c2dec949b5145b70dc2cbb6d0ce128b"),
}
ARENAS = {"long": {"q": 19302208, "down": 57882176}, "native16": {"q": 19369280, "down": 58082880},
          "grouped": {"q": 19369280, "down": 58082880}}

# Publication binds the complete sanitized inventory. New windows need a new review.
PUBLISHED = {
    "long": "8f50e7d98ddd5008e11d76d8b25fe63d29b4faa51f42dc574683f7aef223a8b2",
    "native16": "0ee285da17ba5bd85420551f6a763f3cd7ab80f7da32240c10e483ae05ad672c",
    "grouped": "f3de36e57ca9078ba67b80e741d564ff1affc58b27d33018ba44e967b86064dd",
}


def comparisons(profile):
    if profile == "grouped":
        return ((GROUPED, W12), (GROUPED, NATIVE), (W12, NATIVE))
    terminal = PROFILES[profile][-1]
    return ((SIMD, SHORT), (SIMD, W12), (SIMD, terminal), (SHORT, W12), (SHORT, terminal))


def image_catalog(profile):
    return {key: IMAGES[key] for arm in PROFILES[profile] for key in STAGES[arm]}


def readback_names(arm):
    basic = ("codes", "status", "f32")
    return (*basic, "peak.bin") if arm in (SIMD, GROUPED, NATIVE) else basic


def storage(arm, n, k):
    groups = k // 32
    if arm in (SIMD, GROUPED, SHORT):
        active = ((groups - 1) * (2 if arm == SHORT else 4) + 32) * 32
        return dict(input_bytes=active, resident_weight_bytes=n * k + n * groups * 2,
                    macs_per_n32=groups, weight_scale_count=n * groups,
                    **({"peak_scratch_bytes": k // 1024 * 8 * 64} if arm in (SIMD, GROUPED) else {}))
    chunks = k // 512
    byte_count = n * k * 3 // 2 if arm == W12 else n * k * 2
    return dict(input_bytes=k * 32, resident_weight_bytes=byte_count + n * chunks * 4,
                macs_per_n32=2 * chunks, weight_scale_count=n * chunks,
                **({"peak_scratch_bytes": chunks * 4 * 64} if arm == NATIVE else {}))


def design(profile, pairs, first):
    """Yield the declared diagnostic and interleaved AB/BA submission sequence."""
    arms = PROFILES[profile]
    for position, arm in enumerate(arms):
        yield -1, -1, "diag", position, arm
    routes = comparisons(profile)
    for block in range(pairs):
        offset = block % len(routes)
        for ordinal in range(len(routes)):
            ix = (offset + ordinal) % len(routes)
            a, b = routes[ix]
            orders = ("AB", "BA") if (block + ordinal + (first == "BA")) % 2 == 0 else ("BA", "AB")
            for order in orders:
                yield block, ix, order, 0, a if order == "AB" else b
                yield block, ix, order, 1, b if order == "AB" else a


def statistics(trials, profile):
    """Recreate each paired order and the recorded pooled stratified interval."""
    routes = comparisons(profile)
    samples = [{"AB": [], "BA": []} for _ in routes]
    runs = [r for r in trials if r[0] >= 0]
    for a, b in zip(runs[::2], runs[1::2], strict=True):
        _, ix, direction, *_ = a
        if direction == "BA":
            a, b = b, a
        samples[ix][direction].append(a[6] / b[6])
    rng = Random(SEED)
    result = {}
    for (a, b), orders in zip(routes, samples, strict=True):
        estimates = sorted(median([rng.choice(values) for values in orders.values() for _ in values]) for _ in range(RESAMPLES))
        result[f"{a}-vs-{b}"] = dict(n_by_order={key: len(values) for key, values in orders.items()},
            median_by_order={key: median(values) for key, values in orders.items()}, ratios_by_order=orders,
            pooled=median([v for values in orders.values() for v in values]),
            stratified_pair_bootstrap_95pct=[estimates[250], estimates[9750]], seed=SEED, resamples=RESAMPLES)
    return result


def validate_case(case, profile):
    required = {"window", "id", "projection", "pd", "pairs", "first", "shape", "input_sha256", "source_weight_sha256", "oracle_sha256",
                "images", "outputs", "accuracy", "resident", "arena_bytes", "queues", "sampled_hbm_bytes", "hbm_trace", "readbacks", "waits",
                "timed_transfer_bytes", "trials", "timing", "weight_representation_count", "grouped_weight_sha256", "schedules"}
    require(set(case) == required and case["timing"] == TIMING, "precision schema or timing boundary")
    kind, pd = case["projection"], case["pd"]
    n, k, x, weights, oracle = GEOMETRIES[kind]
    require(type(pd) is int and pd in (0, 1) and case["id"] == f"{case['window']}/{kind}-pd{pd}", "precision case identity")
    require(case["shape"] == [1, n, k, n] and all(type(i) is int for i in case["shape"]), "precision shape or pitch")
    require((case["input_sha256"], case["source_weight_sha256"], case["oracle_sha256"]) == (x, weights, oracle), "precision fixture identity")
    require(case["arena_bytes"] == ARENAS[profile][kind] and case["weight_representation_count"] == 3, "precision resident capacity")
    certificate = case["grouped_weight_sha256"]
    require((set(certificate) == {"w", "s"} and all(map(ishash, certificate.values()))) if profile == "grouped" else certificate is None,
            "precision grouped W/S identity")
    expected_schedules = dict(simd=[1, k // 32, 3, 5 if kind == "q" else 3], split=[k, 512, 8 if kind == "q" else 4, 1])
    if profile != "long":
        expected_schedules["native"] = [1, k, 512, 4, 4]
    require(case["schedules"] == expected_schedules, "precision pack schedules")
    arms = PROFILES[profile]
    require(case["images"] == image_catalog(profile), "precision image identity")
    require(case["resident"] == {arm: storage(arm, n, k) for arm in arms}, "precision per-arm capacity or field coverage")
    require(set(case["outputs"]) == set(case["accuracy"]) == set(arms), "precision output inventory")
    for arm in arms:
        output, metric = case["outputs"][arm], case["accuracy"][arm]
        require(set(output) == set(readback_names(arm)) and all(map(ishash, output.values())), "precision output bytes")
        require(set(metric) == {"relative_l2", "max_abs"} and 0 <= metric["relative_l2"] <= .001 and 0 <= metric["max_abs"]
                and all(type(v) in (int, float) and isfinite(v) for v in metric.values()), "precision row metrics")
    pairs = case["pairs"]
    require(type(pairs) is int and (pairs == 12 if profile != "grouped" else pairs in (4, 12, 20)) and case["first"] in ("AB", "BA"),
            "precision paired sampling scope")
    telemetry(case)
    require(case["sampled_hbm_bytes"][1 - pd] == 0 and case["timed_transfer_bytes"] == 0, "precision foreign-domain occupancy or transfers")
    rows, count, readbacks, stop = case["trials"], 0, 0, 0
    require(case["waits"] == len(rows) and rows[0][5] == 0, "precision terminal waits or relative clock origin")
    for want, row in zip(design(profile, pairs, case["first"]), rows, strict=True):
        require(len(row) == 9 and tuple(row[:5]) == want and all(type(v) is int for v in (*row[:2], row[3], *row[5:])), "precision trial layout")
        arm, start, elapsed, launch, wait = row[4:]
        require(start >= stop and min(launch, wait) >= 0 and 0 < launch + wait <= elapsed, "precision timing clocks")
        stop = start + elapsed
        count += len(STAGES[arm])
        readbacks += len(readback_names(arm))
    require(case["readbacks"] == readbacks and len(case["queues"]) == 2, "precision evidence count")
    for domain, queue in enumerate(case["queues"]):
        require(len(queue) == 8 and all(type(x) is int and x >= 0 for x in queue)
                and sum(queue) == (count if domain == pd else 0), "precision physical task attribution")


def validate(document):
    require(set(document) == {"schema", "scope", "profile", "provider_sha256", "windows", "cases"} and document["schema"] == SCHEMA
            and document["scope"] == SCOPE and document["profile"] in PROFILES
            and document["provider_sha256"] == PROVIDER, "precision document or provider identity")
    profile, windows, cases = document["profile"], document["windows"], document["cases"]
    require(windows and cases and len({case["id"] for case in cases}) == len(cases), "precision inventory")
    for window, witness in windows.items():
        require(window.startswith("window-") and window[7:].isdigit() and set(witness) == {"receipt_sha256", "manifest_sha256", "window_sha256"}
                and all(map(ishash, witness.values())), "precision anonymous window identity")
        seen = {(c["projection"], c["pd"]) for c in cases if c["window"] == window}
        require(seen == {(kind, pd) for kind in GEOMETRIES for pd in {d for _, d in seen}}
                and seen and (profile == "grouped" or len(seen) == 4), "precision confirmed projection/domain coverage")
    require(set(windows) == {c["window"] for c in cases}, "precision window coverage")
    for c in cases:
        validate_case(c, profile)


def measure(case, profile):
    results = statistics(case["trials"], profile)
    median_ns = {arm: median(t[6] for t in case["trials"] if t[0] >= 0 and t[4] == arm) for arm in PROFILES[profile]}
    return dict(id=case["id"], pairs_per_order=case["pairs"], median_ns=median_ns, statistics=results)


def replay(document):
    try:
        validate(document)
        require(PUBLISHED.get(document["profile"]) == canonical(document), "unregistered or changed precision evidence")
        return [measure(case, document["profile"]) for case in document["cases"]]
    except (TypeError, IndexError, KeyError, AttributeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("malformed precision evidence") from exc


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("ledger", nargs="+", type=Path)
    args = cli.parse_args()
    for path in args.ledger:
        raw = path.read_bytes()
        rows = replay(json.loads(raw))
        print(json.dumps(dict(sha256=sha256(raw).hexdigest(), results=rows), allow_nan=False))


if __name__ == "__main__":
    main()
