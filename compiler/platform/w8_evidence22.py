# SPDX-License-Identifier: Apache-2.0
"""Offline Portfolio replay of measured, complete W15 and W22 vLLM request groups.

The public receipt identifies an archival stack. It cannot qualify a fresh
deployment: prompt tokens, private model/stack identities and worker IDs
are absent from the public aggregate. The Registry callbacks return archived
descriptors and have no access to the vLLM worker or K200.
"""
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

from compiler import portfolio
from tools import replay_vllm15 as w15

_PUBLISHED = {
    2688: "a98ae09f2730bb264685f8b196e83eb88ce9cd9502210f12692f482fae3c6726",
    2492: "2a2ac7a67c51e5e9a225a428fd1ea5eafdaebef44a103e8d0b8a4612c426978f",
    2304: "3b7940983d53bc72ea970951ef22bd58471c3fea7006f24f082c265b13217ce8",
}

LEGACY = "vllm15-legacy-xdnn-w8a16"
K2RT = "vllm15-k2rt-xdnn-w8a16"
W22_LEGACY = "w22-legacy-xdnn-w8a16"
W22_K2RT = "w22-k2rt-xdnn-w8a16"
_W22_ARCHIVE = "7f43462f3ba7f57874ba81b225ba33b30e9cb94a701985cd48ce7038fe105fe7"
_W22_SCOPE = "w22-single-pd-vllm-cpu-0.25.1-w8a16-abba"
_W22_HISTORY = "56924d6e959ecebef7cc90ace20c19ab6b46882d8a09c8cc2e78919eac4dfd08"
_W22_COMPARISONS = (
    "historical_vs_first_control",
    "current_vs_historical_first_control",
    "current_vs_corresponding_historical_arm",
    "current_vs_first_control",
    "current_vs_last_control",
)
_CONTRACT = "vllm-archived-sse-client-index"
_PRECISION = "w8a16-fp16-model"
_PLACEMENT = "ordinal-0/physical-pd{}-xdnn-fc-and-swiglu+host-attention-kv-sampling"
_OWNERS = ("legacy-owning-vllm-worker-graceful-drain",
           "k2rt-opening-process-and-thread-explicit-close")
_INPUT = portfolio.View("vllm-loopback-api-request-group", "host")
_OUTPUT = portfolio.View("vllm-loopback-sse-client-indexed-token-group", "host")


@dataclass(frozen=True)
class Workload:
    group: str
    shape: tuple
    precision: str
    placement: str
    owners: tuple
    stack: str
    profile: str
    arms: tuple
    arena_mib: int
    budget_bytes: tuple


@dataclass(frozen=True)
class MeasuredArm:
    recipe: str
    arm_indices: tuple
    samples_ns: tuple
    ready_ns: tuple
    peak_hbm_bytes: tuple
    committed_tokens: int
    physical_tasks: tuple
    proof: str

    @property
    def tokens_per_second(self):
        return tuple(1e9 * self.committed_tokens / wall_ns for wall_ns in self.samples_ns)

    def offer(self, operation, hardware):
        return portfolio.Offer(self.recipe, (operation,), _INPUT, _OUTPUT, hardware,
                               frozenset(), _CONTRACT, self.peak_hbm_bytes,
                               self.samples_ns, self.proof)


@dataclass(frozen=True)
class MeasuredGroup:
    control: MeasuredArm
    candidate: MeasuredArm
    client_index_equivalent: bool
    control_index_equivalent: bool = True

    def bindings(self, operation, limits):
        control = self.control.offer(operation, limits.hardware)
        candidate = self.candidate.offer(operation, limits.hardware)
        portfolio.check(self.control_index_equivalent, "legacy control client indices differ; timing only")
        portfolio.check(control.fits(limits), "legacy control exceeds the physical HBM budget")
        yield control, lambda: self.control

        # Indices run in chronological order per recipe. Align the samples
        # by their adjacent AB and BA pairs. Register comparisons only
        # with exact indexed outputs and a strictly agreed winner.
        ab, ba = (b - a for a, b in zip(control.samples_ns, candidate.samples_ns, strict=True))
        if (self.client_index_equivalent and candidate.fits(limits)
                and (ab > 0 and ba > 0 or ab < 0 and ba < 0)):
            yield candidate, lambda: self.candidate


@dataclass(frozen=True)
class StartupFailure:
    arena_mib: int
    receipt_sha256: str
    upload_status: int
    subsequent_fc_status: int
    returned_sse: int
    plugin_reported_cpu_fallback: bool
    peak_hbm_bytes: tuple
    healthy_idle_after: bool


@dataclass(frozen=True)
class ArchivedReplay:
    arena_mib: int
    profile: str
    archive_sha256: str
    receipt_sha256: str
    context_limit: int
    groups: tuple
    failure: StartupFailure | None = None
    physical_pd: int = 1

    @property
    def stack(self):
        return portfolio.digest(("vllm-cpu-0.25.1", "OpenBMB/MiniCPM5-2B", w15.LEGACY_ABI,
                                 self.archive_sha256, self.receipt_sha256))

    def workload(self, group, *, budget_bytes):
        """Return the exact archival key for one complete timed request group."""
        portfolio.check(self.failure is None, "startup failed: K2RT_NOMEM; no calibrated route")
        portfolio.check(portfolio.vector(budget_bytes) and len(budget_bytes) == 2,
                        "physical HBM budget must contain PD0 and PD1 bytes")
        for name, choices, http_requests, tokens in w15.WORKLOAD:
            if group == name:
                return Workload(group, (self.context_limit, choices, http_requests, tokens),
                                _PRECISION, _PLACEMENT.format(self.physical_pd), _OWNERS, self.stack, self.profile,
                                w15.ORDER, self.arena_mib, budget_bytes)
        raise ValueError("unknown archived request group")

    def inspect(self, key):
        """Report measured arms even if switching fails the portfolio gate."""
        portfolio.check(type(key) is Workload, "archived workload key")
        portfolio.check(key == self.workload(key.group, budget_bytes=key.budget_bytes),
                        "archived workload identity mismatch")
        return next(measured for name, measured in self.groups if name == key.group)

    def register(self, registry, key):
        """Register eligible archival offers and return the Registry query tuple."""
        measured = self.inspect(key)
        # The whole-group operation is deliberately opaque to graph lowering.
        # Its digest binds scope, evidence, exact budget and timing contract.
        op = portfolio.Op("archived-complete-sse-workload", key.shape, key.precision,
                          portfolio.digest(key))
        limits = portfolio.Limits(key.placement, frozenset(), frozenset((_CONTRACT,)),
                                  key.budget_bytes)
        registry.register_many(measured.bindings(op, limits))
        return (op,), _INPUT, _OUTPUT, limits

    def select(self, key):
        """Select an archival descriptor without launching a service or provider."""
        registry = portfolio.Registry()
        return registry.choose(*self.register(registry, key))


def _group(arms, details, index, tokens, proof):
    group = arms[0]["requests"][index]["group"]

    def measured(recipe, indices):
        rows = tuple(arms[i] for i in indices)
        return MeasuredArm(
            recipe, indices, tuple(row["requests"][index]["wall_ns"] for row in rows),
            tuple(row["ready_ns"] for row in rows),
            tuple(max(row["peak_hbm_bytes"][pd] for row in rows) for pd in (0, 1)),
            tokens, tuple(tuple(row["physical_tasks"]) for row in rows),
            portfolio.digest((proof, group, recipe, indices)),
        )

    # Four arms equal to the first control proves equality to the last
    # control, also in the 2688 ledger where only the first anchor is saved.
    equivalent = all(row["different_indices_from_first"][group] == 0
                     and (row["different_indices_same_provider"] or {}).get(group, 0) == 0
                     and row.get("different_indices_from_last_control", {}).get(group, 0) == 0
                     for row in details)
    return MeasuredGroup(measured(LEGACY, (0, 3)), measured(K2RT, (1, 2)), equivalent)


def load_vllm15(path, *, expected_arena_mib=None):
    """Verify one byte-pinned public W15 ledger and rederive its observations."""
    raw = Path(path).read_bytes()
    archive_sha256 = sha256(raw).hexdigest()
    arena = next((size for size, digest in _PUBLISHED.items() if digest == archive_sha256), None)
    portfolio.check(arena is not None, "unrecognized vLLM15 archive SHA-256")
    portfolio.check(expected_arena_mib in (None, arena), "archive arena does not match expected arena")
    data = json.loads(raw)
    profile, receipt = data["profile"], data["receipt_sha256"]
    if arena == 2304:
        w15.verify_failed_public(data, arena)
        failure = StartupFailure(arena, receipt, data["upload_status"], data["subsequent_fc_status"],
                                 data["returned_sse"], data["plugin_reported_cpu_fallback"],
                                 tuple(data["peak_hbm_bytes"]), data["healthy_idle_after"])
        return ArchivedReplay(arena, profile, archive_sha256, receipt, 0, (), failure)
    details = w15.verify_public(data, arena)
    arms = data["arms"]
    portfolio.check(all(not (row["ipc"]["unattributed_new_names"] or row["ipc"]["tracker_warnings"])
                        for row in arms), "archive worker IPC cleanup")
    groups = tuple((group, _group(arms, details, index, tokens, archive_sha256))
                   for index, (group, _, _, tokens) in enumerate(w15.WORKLOAD))
    return ArchivedReplay(arena, profile, archive_sha256, receipt, data["context_limit"], groups)



def _w22_index_equivalence(rows):
    metadata = ("group", "choices", "http_requests", "tokens")
    for row, expected in zip(rows, w15.WORKLOAD, strict=True):
        token = row["token_comparisons"]
        portfolio.check(tuple(row[k] for k in metadata) == expected
                        and set(token) == set(_W22_COMPARISONS)
                        and all(len(items) == 4 for items in token.values()),
                        "W22 indexed request shape or comparison inventory")

    equivalent = {}
    for scope in _W22_COMPARISONS:
        arm_differences = []
        for arm in range(4):
            comparisons = [dict(row["token_comparisons"][scope][arm],
                                **{key: row[key] for key in metadata}) for row in rows]
            arm_differences.append(w15.check_comparison(comparisons))
        for row in rows:
            group = row["group"]
            equal = all(differences[group] == 0 for differences in arm_differences)
            portfolio.check(not equal or all(
                stats["complete_sequence_multiset_equal"] for stats in row["token_comparisons"][scope]),
                "W22 indexed equality and sequence multiset contradict")
            equivalent[group, scope] = equal
    return equivalent


def _window_summary(window, archive_sha256):
    """Recompute admission from one verified redacted W22 window."""
    portfolio.check(set(window) == {
        "schema", "receipt_sha256", "status", "arena_mib", "physical_pd",
        "historical_physical_pd", "arm_order", "timing_source", "timing_scope",
        "numerics_pass", "verified_sse", "ready_ns", "peak_hbm_bytes",
        "physical_tasks", "explicit_owner_close", "groups",
    } and window["schema"] == 1 and window["status"] == "recorded"
        and portfolio.pin(window["receipt_sha256"]) and window["arena_mib"] == 2688
        and type(window["physical_pd"]) is int and window["physical_pd"] in (0, 1)
        and window["historical_physical_pd"] == 1 and tuple(window["arm_order"]) == w15.ORDER
        and window["timing_source"] == "client monotonic clock"
        and window["timing_scope"] == "complete request group; startup readiness is separate"
        and window["verified_sse"] == [15] * 4
        and window["explicit_owner_close"] == [False, True, True, False],
        "W22 window identity or completion")
    pd = window["physical_pd"]
    peaks, tasks = window["peak_hbm_bytes"], window["physical_tasks"]
    ready = window["ready_ns"]
    portfolio.check(len(ready) == len(peaks) == len(tasks) == 4 and
                    portfolio.vector(tuple(ready), 1), "W22 process readiness")
    for row in (*peaks, *tasks):
        portfolio.check(len(row) == 2 and portfolio.vector(tuple(row)) and row[pd] > 0
                        and row[1 - pd] == 0, "W22 measured physical placement")
    portfolio.check([row[pd] for row in tasks] == [410148, 410134, 410134, 410148]
                    and min(peaks[i][pd] for i in (1, 2)) >= window["arena_mib"] << 20,
                    "W22 dispatch counts or arena")
    indexed = _w22_index_equivalence(window["groups"])
    groups = []
    for row in window["groups"]:
        group, tokens = row["group"], row["tokens"]
        portfolio.check(set(row) == {"group", "choices", "http_requests", "tokens", "timing",
                        "client_index_equivalent", "historical_client_index_equivalent",
                        "performance_scope", "token_comparisons"}, "W22 request group fields")
        original = indexed[group, "historical_vs_first_control"]
        control_indexed = all(row["token_comparisons"][scope][i]["first_difference_counts"] ==
                              {"equal": row["choices"]}
                              for scope in ("current_vs_historical_first_control", "current_vs_first_control")
                              for i in (0, 3))
        equivalent = all(indexed[group, scope] for scope in ("current_vs_historical_first_control",
                                                             "current_vs_first_control",
                                                             "current_vs_last_control"))
        portfolio.check(row["client_index_equivalent"] is equivalent and
                        row["historical_client_index_equivalent"] is original and
                        row["performance_scope"] == ("same-index-comparison" if equivalent and original
                                                     else "timing-only"), "W22 numerical admission drift")
        portfolio.check(set(row["timing"]) == {"historical", "current"}, "W22 timing windows")
        for timing in row["timing"].values():
            walls = tuple(timing["wall_ns"])
            portfolio.check(set(timing) == {"wall_ns", "tokens_per_second", "ttft_median_ns",
                            "tpot_median_ns", "candidate_over_control_tokens_per_second"}
                            and len(walls) == 4 and portfolio.vector(walls, 1)
                            and timing["tokens_per_second"] == [1e9 * tokens / ns for ns in walls]
                            and timing["candidate_over_control_tokens_per_second"] ==
                            {"AB": walls[0] / walls[1], "BA": walls[3] / walls[2]},
                            "W22 measured request timing")
            for field in ("ttft_median_ns", "tpot_median_ns"):
                portfolio.check(len(timing[field]) == 4 and all(
                    type(n) in (int, float) and 0 < n <= wall
                    for n, wall in zip(timing[field], walls, strict=True)), "W22 timing median")
        wall = row["timing"]["current"]["wall_ns"]

        def arm(recipe, indices):
            return MeasuredArm(recipe, indices, tuple(wall[i] for i in indices),
                               tuple(ready[i] for i in indices),
                               tuple(max(peaks[i][lane] for i in indices) for lane in (0, 1)),
                               tokens, tuple(tuple(tasks[i]) for i in indices),
                               portfolio.digest((archive_sha256, window["receipt_sha256"], pd, group, recipe, indices)))

        groups.append((group, MeasuredGroup(arm(W22_LEGACY, (0, 3)), arm(W22_K2RT, (1, 2)),
                                            equivalent and original, control_indexed)))
    portfolio.check(window["numerics_pass"] is all(row["client_index_equivalent"]
                    for row in window["groups"]), "W22 numerical completion summary")
    return ArchivedReplay(2688, f"{_W22_SCOPE}-pd{pd}", archive_sha256,
                          window["receipt_sha256"], 512, tuple(groups), physical_pd=pd)


def load_vllm22(path, *, physical_pd):
    """Open one exact physical domain from the published W22 evidence package."""
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    portfolio.check(digest == _W22_ARCHIVE, "unrecognized W22 archive SHA-256")
    data = json.loads(raw)
    portfolio.check(set(data) == {"schema", "scope", "historical_receipt_sha256", "windows"}
                    and data["schema"] == 1 and data["scope"] == _W22_SCOPE
                    and data["historical_receipt_sha256"] == _W22_HISTORY, "W22 archive identity")
    windows = [_window_summary(window, digest) for window in data["windows"]]
    pds = [window.physical_pd for window in windows]
    portfolio.check(pds and len(set(pds)) == len(pds)
                    and len({window.receipt_sha256 for window in windows}) == len(windows),
                    "duplicate W22 window identity")
    portfolio.check(type(physical_pd) is int and physical_pd in pds, "physical PD has no W22 evidence")
    return windows[pds.index(physical_pd)]

def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("--arena-mib", type=int, choices=tuple(_PUBLISHED))
    cli.add_argument("--group", choices=[row[0] for row in w15.WORKLOAD])
    cli.add_argument("--budget-bytes", type=int, nargs=2, metavar=("PD0", "PD1"))
    cli.add_argument("--physical-pd", type=int, choices=(0, 1),
                     help="open the W22 archive for this exact physical PD")
    args = cli.parse_args()
    if args.physical_pd is not None:
        if args.arena_mib not in (None, 2688):
            cli.error("the W22 evidence is fixed to 2688 MiB")
        replay = load_vllm22(args.ledger, physical_pd=args.physical_pd)
    else:
        replay = load_vllm15(args.ledger, expected_arena_mib=args.arena_mib)
    if replay.failure is not None:
        if args.group or args.budget_bytes:
            cli.error("startup failed: K2RT_NOMEM; no calibrated route")
        result = {"startup_failure": asdict(replay.failure)}
    else:
        if args.group is None or args.budget_bytes is None:
            cli.error("successful archives require --group and --budget-bytes")
        key = replay.workload(args.group, budget_bytes=tuple(args.budget_bytes))
        measured = replay.inspect(key)
        result = dict(workload=asdict(key), client_index_equivalent=measured.client_index_equivalent,
                      control_index_equivalent=measured.control_index_equivalent)
        if measured.control_index_equivalent:
            result["decision"] = replay.select(key).record()
        else:
            result.update(decision=None, selection_status="timing-only")
        for label, arm in (("legacy", measured.control), ("k2rt", measured.candidate)):
            result[label] = dict(asdict(arm), tokens_per_second=arm.tokens_per_second)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
