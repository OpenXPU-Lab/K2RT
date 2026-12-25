# SPDX-License-Identifier: Apache-2.0
"""Audit and collect independent WikiText-2 pair results without model access."""

import hashlib
import json
import math
import os
from pathlib import Path
import re


PRODUCER_SCHEMA = "wiki57-independent-pair-v1"
SHARD_SCHEMA = "wiki57-independent-pair-shard-v1"
COLLECTION = "wiki60-independent-pair-collection-v1"
ROLES = ("reference", "candidate")
POINTS = ("kl", "logit_linf", "absolute_nll_delta")
PPL = re.compile(rb"Final estimate: PPL = ([0-9]+\.[0-9]{4})(?=[ \r\n])")
SHARD = re.compile(r"shard-(0|[1-9][0-9]*)\Z")


def encoded(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")


def directory(a, path):
    a.need(path.is_dir() and not path.is_symlink(), "expected a real result directory")
    return path


def contract(a, doc):
    a.fields(doc, "schema comparison corpus protocol shape reducer arms coverage vocabulary_sha256", "pair contract")
    a.need(doc["schema"] == PRODUCER_SCHEMA and doc["corpus"] == a.CORPUS and doc["protocol"] == a.PROTOCOL,
           "contract corpus or protocol differs")
    for key in ("vocabulary_sha256", "reducer"):
        a.pin(doc[key], key)
    fields = doc["shape"]
    a.fields(fields, "tokens vocab bos sequence_sha256", "token contract")
    shape = a.Shape(a.integer(fields["tokens"], "token count", 512, 4000000),
                    a.integer(fields["vocab"], "vocabulary size", 2, 262144),
                    a.integer(fields["bos"], "BOS", 0, 1),
                    a.pin(fields["sequence_sha256"], "complete token sequence"))
    expected = {"complete_chunks": shape.chunks, "tail_tokens": shape.tokens % 512,
                "total_scored_targets": shape.chunks * 255}
    a.fields(doc["coverage"], "complete_chunks tail_tokens total_scored_targets", "coverage")
    for key, value in expected.items():
        a.integer(doc["coverage"][key], key, value, value)
    arms = doc["arms"]
    a.fields(arms, "reference candidate", "roles")
    for role in ROLES:
        arm = arms[role]
        extra = " device gpu_layers" if arm.get("backend") == "device" else ""
        a.fields(arm, "executable model dependencies environment_sha256 backend" + extra, "role identity")
        for key in ("executable", "model", "environment_sha256"):
            a.pin(arm[key], key)
        a.need(type(arm["dependencies"]) is list, "dependency list differs")
        for dep in arm["dependencies"]:
            a.pin(dep, "dependency")
        a.need(arm["backend"] in ("cpu", "device"), "unknown role backend")
        if extra:
            a.integer(arm["gpu_layers"], "offloaded layers", 1, 999)
            a.need(isinstance(arm["device"], str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", arm["device"]) and
                   arm["device"].lower() != "none", "device selector differs")
    same = arms["reference"]["model"] == arms["candidate"]["model"]
    if doc["comparison"] == "same-gguf":
        a.need(same, "same-GGUF roles name different model files")
    else:
        a.need(doc["comparison"] == "cpu-precision" and not same and all(x["backend"] == "cpu" for x in arms.values()),
               "CPU-precision roles require different models and CPU backends")
    return shape


def shards_for(shape):
    return {first: 1 if first == 0 else min(12, shape.chunks - first)
            for first in (0, *range(1, shape.chunks, 12))}


def geometry(a, shape, first, count):
    return {"first": first, "n": count, "sequence": shape.sequence,
            "meta": a.digest(shape.meta(first, count)), "bytes": count * 255 * shape.vocab * 4}


def same_geometry(a, observed, expected):
    a.fields(observed, "first n sequence meta bytes", "capture geometry")
    a.need(all(type(observed[key]) is type(value) and observed[key] == value for key, value in expected.items()),
           "capture sequence, offset, extent or meta differs")


def upstream(a, path, logs, count):
    directory(a, path)
    a.fields(logs, "out err", "producer log hashes")
    wanted = f"over {count} chunks, n_ctx=512, batch_size=512, n_seq=1".encode("ascii")
    seen, ppl = 0, []
    for name in ("out", "err"):
        source = a.ordinary(path / name)
        snap = a.snapshot(source.stat())
        a.need(snap[2] <= 4 << 20, "producer log exceeds cap")
        data = source.read_bytes()
        a.need(a.snapshot(source.stat()) == snap and a.digest(data) == a.pin(logs[name], "producer log"),
               "producer log SHA differs")
        for line in data.splitlines(keepends=True):
            a.need(len(line) < 1 << 20, "oversized upstream log line")
            seen += int(wanted in line)
            ppl.extend(PPL.findall(line))
    a.need(seen == len(ppl) == 1, "upstream score or shape is missing or repeated")
    return float(ppl[0])


def point_scan(a, path, table_sha, merged):
    """Second bounded pass. First pass already checked syntax and positions."""
    body = hashlib.sha256()
    peaks = {}
    with a.ordinary(path).open("rb") as source:
        body.update(source.readline(512))
        for line in iter(lambda: source.readline(512), b""):
            a.need(len(line) < 512 and line.endswith(b"\n"), "position table changed during extreme scan")
            body.update(line)
            merged.update(line)
            chunk, pos, target, base, cand, kl, agree, linf, _ = line.split()
            delta = float(cand) - float(base)
            point = {"chunk": int(chunk), "logit_position": int(pos), "global_target": int(target),
                     "target_position": int(pos) + 1, "nll_candidate_minus_reference": delta,
                     "top1_agrees": agree == b"1"}
            for name, value in zip(POINTS, (float(kl), float(linf), abs(delta)), strict=True):
                if name not in peaks or value > peaks[name]["value"]:
                    peaks[name] = dict(point, value=value)
    a.need(body.hexdigest() == table_sha, "position table SHA changed during extreme scan")
    return peaks


def verify_shard(a, path, binding, mode, shape, first, count, merged, pin=None):
    file = path / "pair.json"
    receipt_sha = a.hash_file(file)
    a.need(pin is None or receipt_sha == pin, "shard receipt drifted from external pin")
    receipt = a.read_json(file, receipt_sha)
    a.fields(receipt, "schema contract_sha256 comparison geometry targets reference candidate score_bytes_equal stats",
             "pair shard")
    a.need([receipt[k] for k in ("schema", "contract_sha256", "comparison")] == [SHARD_SCHEMA, binding, mode],
           "shard belongs to a different contract or role mode")
    expected = geometry(a, shape, first, count)
    same_geometry(a, receipt["geometry"], expected)
    rows = count * 255
    a.integer(receipt["targets"], "scored rows", rows, rows)
    scores, ppls = {}, {}
    for role in ROLES:
        arm = receipt[role]
        a.fields(arm, "score upstream_ppl elapsed_seconds logs", "producer")
        a.metric(arm["elapsed_seconds"], "producer duration")
        fields = arm["score"]
        a.fields(fields, "first n sequence meta bytes score", "producer score")
        scores[role] = a.pin(fields["score"], "raw FP32 score SHA")
        same_geometry(a, {key: fields[key] for key in expected}, expected)
        ppls[role] = upstream(a, path / role, arm["logs"], count)
        a.need(a.metric(arm["upstream_ppl"], "recorded PPL") == ppls[role], "recorded PPL differs from producer log")
    equal = scores["reference"] == scores["candidate"]
    a.need(receipt["score_bytes_equal"] is equal, "reported raw score identity disagrees with hashes")
    stats = receipt["stats"]
    a.fields(stats, "nll_cpu nll_arm kl_sum top1_agree max_abs sq_error_sum table cpu_nll arm_nll", "pair statistics")
    a.validate_metrics(stats, count, shape.vocab)
    table = path / "positions.tsv"
    actual, table_sha, prior, arm = a.read_positions(table, shape, first, count)
    a.match_metrics(stats, actual)
    a.need([stats[key] for key in ("table", "cpu_nll", "arm_nll")] == [table_sha, prior, arm],
           "TSV or NLL vector fingerprint differs")
    a.check_ppl(actual["nll_cpu"], rows, ppls["reference"])
    a.check_ppl(actual["nll_arm"], rows, ppls["candidate"])
    if equal:
        a.need(actual["top1_agree"] == rows and prior == arm and
               actual["kl_sum"] == actual["max_abs"] == actual["sq_error_sum"] == 0,
               "same raw scores disagree with position statistics")
    extrema = point_scan(a, table, table_sha, merged)
    return {"first": first, "blocks": count, "targets": rows, "receipt_sha256": receipt_sha,
            "positions_sha256": table_sha, "score_sha256": scores, "score_bytes_equal": equal,
            "nll_vector_sha256": {"reference": prior, "candidate": arm}, "stats": actual, "extremes": extrema}


def metrics(shards, vocab):
    totals = {key: math.fsum(row["stats"][key] for row in shards)
              for key in ("nll_cpu", "nll_arm", "kl_sum", "sq_error_sum")}
    n = sum(row["targets"] for row in shards)
    agree = sum(row["stats"]["top1_agree"] for row in shards)
    return {"targets": n, "logits": vocab * n,
            "nll_reference": totals["nll_cpu"], "nll_candidate": totals["nll_arm"],
            "ppl_reference": math.exp(totals["nll_cpu"] / n), "ppl_candidate": math.exp(totals["nll_arm"] / n),
            "mean_nll_candidate_minus_reference": (totals["nll_arm"] - totals["nll_cpu"]) / n,
            "kl_reference_to_candidate": totals["kl_sum"] / n, "top1_agreements": agree,
            "top1_fraction": agree / n, "max_abs": max(r["stats"]["max_abs"] for r in shards),
            "rmse": math.sqrt(totals["sq_error_sum"] / (n * vocab)),
            "extremes": {key: min((row["extremes"][key] for row in shards),
                                  key=lambda x: (-x["value"], x["global_target"])) for key in POINTS}}


def collect(a, roots, binding, pins=None):
    accepted, failed, locations = [], [], {}
    common = None
    expected = None
    for root in roots:
        directory(a, root)
        current = a.read_json(root / "contract.json", binding)
        a.need(a.digest(encoded(current)) == binding, "pair contract is not canonical")
        if common is None:
            common = current
            shape = contract(a, common)
            expected = shards_for(shape)
        for child in root.iterdir():
            if not child.name.startswith("shard-"):
                continue
            match = SHARD.fullmatch(child.name)
            a.need(match is not None, "malformed shard directory name")
            first = int(match.group(1))
            a.need(first in expected and first not in locations, "duplicate or off-grid shard")
            locations[first] = directory(a, child)
    a.need(common is not None, "at least one contract root is required")
    merged = hashlib.sha256(a.HEADER)
    for first, child in sorted(locations.items()):
        if os.path.lexists(child / "failure.json"):
            a.ordinary(child / "failure.json")
            a.need(not os.path.lexists(child / "pair.json"), "failed shard also claims a completed receipt")
            failed.append(first)
        elif os.path.lexists(child / "pair.json"):
            a.need(pins is None or first in pins, "successfully archived shard lacks an external receipt pin")
            accepted.append(verify_shard(a, child, binding, common["comparison"], shape, first, expected[first],
                                         merged, None if pins is None else pins[first]))
        else:
            failed.append(first)
    present = {r["first"] for r in accepted}
    a.need(pins is None or present == set(pins), "unused or missing external receipt pin")
    gaps = [[first, count] for first, count in expected.items() if first not in present]
    complete = not gaps
    total = sum(x["targets"] for x in accepted)
    a.need(not complete or total == 255 * shape.chunks, "unexpected complete denominator")
    return {"schema": COLLECTION, "contract_sha256": binding, "contract": common, "complete": complete,
            "scored_logit_positions": [256, 510], "scored_target_positions": [257, 511],
            "expected_shards": len(expected), "accepted_shards": len(accepted),
            "covered_blocks": sum(r["blocks"] for r in accepted), "covered_targets": total,
            "unscored_targets_in_complete_blocks": 257 * shape.chunks,
            "missing_shards": gaps, "failed_or_incomplete_starts": failed,
            "external_receipt_pins_checked": pins is not None, "positions_sha256": merged.hexdigest(),
            "matching_score_shards": [r["first"] for r in accepted if r["score_bytes_equal"]],
            "all_score_shards_byte_equal": complete and all(r["score_bytes_equal"] for r in accepted),
            "shards": accepted, "full_metrics": metrics(accepted, shape.vocab) if complete else None}


def replay(a, data):
    """Recompute a collected summary from compact shard statistics, without claiming a raw audit."""
    a.need(data["schema"] == COLLECTION, "wrong collection schema")
    common = data["contract"]
    binding = a.pin(data["contract_sha256"], "contract")
    a.need(a.digest(encoded(common)) == binding, "collection contract SHA differs")
    shape = contract(a, common)
    expected = shards_for(shape)
    subset = data["shards"]
    end = -1
    for row in subset:
        first = row["first"]
        a.need(type(first) is int and first in expected and first > end, "replay shard order or range differs")
        end = first
        count = expected[first]
        a.integer(row["blocks"], "replay blocks", count, count)
        a.integer(row["targets"], "replay targets", 255 * count, 255 * count)
        a.pin(row["receipt_sha256"], "shard receipt")
        a.pin(row["positions_sha256"], "shard TSV")
        for table in ("score_sha256", "nll_vector_sha256"):
            a.fields(row[table], "reference candidate", table)
            for value in row[table].values():
                a.pin(value, table)
        equal = row["score_sha256"]["reference"] == row["score_sha256"]["candidate"]
        a.need(row["score_bytes_equal"] is equal, "replay score hash interpretation differs")
        stats = row["stats"]
        a.validate_metrics(stats, count, shape.vocab)
        if equal:
            a.need(row["nll_vector_sha256"]["reference"] == row["nll_vector_sha256"]["candidate"] and
                   stats["nll_cpu"] == stats["nll_arm"] and stats["top1_agree"] == count * 255 and
                   stats["kl_sum"] == stats["max_abs"] == stats["sq_error_sum"] == 0, "replay equal score statistics differ")
        a.fields(row["extremes"], "kl logit_linf absolute_nll_delta", "extremes")
        for point in row["extremes"].values():
            chunk = a.integer(point["chunk"], "extreme chunk", first, first + count - 1)
            position = a.integer(point["logit_position"], "extreme position", 256, 510)
            a.integer(point["target_position"], "local target", position + 1, position + 1)
            target = chunk * 512 + position + 1
            a.integer(point["global_target"], "global target", target, target)
            a.metric(point["value"], "extreme value")
        a.need(row["extremes"]["logit_linf"]["value"] == stats["max_abs"] and
               row["extremes"]["absolute_nll_delta"]["value"] ==
               abs(row["extremes"]["absolute_nll_delta"]["nll_candidate_minus_reference"]),
               "replay extreme metric differs")
    starts = {r["first"] for r in subset}
    missing = [[first, count] for first, count in expected.items() if first not in starts]
    failed = data["failed_or_incomplete_starts"]
    a.need(type(failed) is list and all(type(item) is int and item in expected and item not in starts for item in failed)
           and failed == sorted(set(failed)), "replayed failed starts disagree with coverage")
    complete = not missing
    a.need(data["complete"] is complete and data["missing_shards"] == missing and
           data["expected_shards"] == len(expected) and data["accepted_shards"] == len(subset) and
           data["covered_blocks"] == sum(s["blocks"] for s in subset) and
           data["covered_targets"] == sum(s["targets"] for s in subset), "replayed coverage differs")
    a.need(data["scored_logit_positions"] == [256, 510] and data["scored_target_positions"] == [257, 511] and
           data["unscored_targets_in_complete_blocks"] == 257 * shape.chunks,
           "replayed score window differs")
    matched = [r["first"] for r in subset if r["score_bytes_equal"]]
    a.need(data["matching_score_shards"] == matched and
           data["all_score_shards_byte_equal"] is (complete and len(matched) == len(subset)),
           "replayed raw score identity differs")
    pooled = metrics(subset, shape.vocab) if complete else None
    reported = data["full_metrics"]
    if complete:
        a.need(set(reported) == set(pooled), "replayed full statistics fields differ")
        for key, expected_value in pooled.items():
            actual = reported[key]
            if type(expected_value) is float:
                a.need(type(actual) in (int, float) and
                       math.isclose(actual, expected_value, rel_tol=5e-13, abs_tol=5e-14),
                       "replayed full numerical statistic differs")
            else:
                a.need(actual == expected_value, "replayed full count or extrema differ")
    else:
        a.need(reported is None, "partial coverage carries full metrics")
    a.pin(data["positions_sha256"], "archived merged positions digest")
    return {"complete": complete, "full_metrics": pooled, "source": "compact_statistics_only"}


def load_receipt_pins(a, path, digest):
    a.need(bool(path) == bool(digest), "external receipt pin file and its SHA are both required")
    if path is None:
        return None
    raw = a.read_json(path, digest)
    result = {}
    for first, value in raw.items():
        a.need(re.fullmatch(r"0|[1-9][0-9]*", first), "malformed external receipt pin key")
        result[int(first)] = a.pin(value, "external shard receipt")
    return result
