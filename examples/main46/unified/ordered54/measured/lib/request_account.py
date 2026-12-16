# SPDX-License-Identifier: Apache-2.0
"""Partition the already reconciled joint ledger at serialized request markers."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from route_audit import inspect
from account_direct import FALLBACK, TX, RX
from account_joint_direct import CALL
from account_hc import PATTERN


BATCH = r"K46 batch layer=(\d+) pd=([01]) rows=(\d+) groups=(\d+) launches=(\d+) waits=4 status=0 first=(\d+) g4=(\d+) g8=(\d+) g16=(\d+) g32=(\d+) ns=(\d+) h2d=(\d+) d2h=(\d+) "
TOP = r"K2RT41 event=top8 seq=(\d+) layer=(\d+) status=0 valid=1 abi_us=\d+ rows=(\d+)"
STAMP = r"^K53 layer=(\d+) rows=(\d+) verified=1 ids_order=([0-9a-f]+) ([0-9a-f]+)$"
GDN = r"K46GDN layer=(\d+) pd=([01]) rows=(\d+) launches=(\d+) waits=(\d+) h2d=(\d+) d2h=(\d+) wall_ns=(\d+)"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def number_rows(pattern, text):
    return [tuple(map(int, match.groups())) for match in re.finditer(pattern, text)]


def overlap52(text, tiles):
    # A ticket records the following CPU plan against this ticket's GU API calls.
    expected = [(t[0], t[1], t[5], u[5], u[2], t[4]//2-t[2])
                for t, u in zip(tiles, tiles[1:]) if u[5] > 0]
    lines = re.findall(r"^K52 prep (.*)$", text, re.M)
    check(len(lines) == text.count("K52 prep ") == len(expected), "K52 transition count")
    ns = active = prep_ns = 0
    for spec, line in zip(expected, lines):
        pairs = [s.split("=",1) for s in line.split()]
        data = dict(pairs)
        check(len(data) == len(pairs), "K52 duplicate fields")
        spans = [tuple(map(int, pair.split(","))) for pair in data.pop("spans").split(";")]
        rec = {k:int(v) for k,v in data.items()}
        check(tuple(rec[k] for k in ("layer","pd","first","next","rows","launches")) == spec
              and rec["overlap"] == 1 and rec["bytes"] > 0 and len(spans) == spec[-1] > 0, "K52 ticket")
        check(rec["issued"] == spans[0][1] and spans[-1][1] <= rec["submitted"] <= rec["completed"]
              and rec["issued"] <= rec["begin"] <= rec["end"], "K52 interval order")
        stop = hits = amount = 0
        for start, end in spans:
            check(stop <= start <= end, "K52 enqueue order")
            stop = end
            portion = max(0, min(end, rec["end"]) - max(start, rec["begin"]))
            hits += portion > 0
            amount += portion
        check((hits, amount) == (rec["intersections"], rec["intersection_ns"]), "K52 overlap")
        ns += amount
        prep_ns += rec["end"]-rec["begin"]
        active += amount > 0
    return dict(transitions=len(lines), active=active, cpu_prepare_ns=prep_ns, host_enqueue_overlap_ns=ns)


def ledger(text, *, required=False):
    calls = number_rows(TOP, text)
    check(len(calls) == text.count("K2RT41 event=top8 "), "partition callback")
    check(not required or calls, "empty request")
    stamps = re.findall(STAMP, text, re.M)
    check(len(stamps) == text.count("K53 layer="), "partition routing trace")
    check([(int(l), int(r)) for l, r, _, _ in stamps] ==
          [(l, r) for _, l, r in calls if r > 1], "partition routing order")
    actual = number_rows(BATCH, text)
    planned = []
    for layer, n, source, order in stamps:
        layer, n = int(layer), int(n)
        check(2 <= n <= 64 and len(source) == n*16 and len(order) == n*2, "partition routing extent")
        routed = inspect(layer, list(struct.iter_unpack("8B", bytes.fromhex(source))), list(bytes.fromhex(order)))
        for tile in routed["after"]["tiles"]:
            planned.append((layer, int(layer >= 22), tile["rows"], sum(tile["groups"]),
                            tile["launches"], tile["first"], *tile["groups"]))
    check(len(actual) == text.count("K46 batch layer=") and
          planned == [t[:10] for t in actual], "partition routing dispatch")

    return operator_counts(text, actual)


def operator_counts(text, actual):
    def op():
        return dict(calls=0, rows=0, launches=0, waits=0, h2d=0, d2h=0, launches_by_pd=[0, 0])

    def add(name, rows, launches, waits, tx, rx, pd=None):
        for k, v in zip(("calls", "rows", "launches", "waits", "h2d", "d2h"), (1, rows, launches, waits, tx, rx)):
            ops[name][k] += v
        if pd is None:
            ops[name]["launches_by_pd"][0] += launches // 2
            ops[name]["launches_by_pd"][1] += launches // 2
        else:
            ops[name]["launches_by_pd"][pd] += launches

    ops = {name: op() for name in ("moe", "gdn", "hc_shared", "qsa_direct", "q6_head")}
    widths = dict(m4=0, m8=0, m16=0, m32=0)
    for _, pd, n, _, launches, _, a, b, c, d, _, tx, rx in actual:
        add("moe", n, launches, 4, tx, rx, pd)
        for key, count in zip(widths, (a, b, c, d)):
            widths[key] += count
    for pd, tx in number_rows(r"K41 layer=\d+ pd=([01]) status=0 launches=36 waits=4 .*? h2d=(\d+) d2h=60736", text):
        add("moe", 1, 36, 4, tx, 60736, pd)
    check(ops["moe"]["rows"] == sum(r for _, _, r in number_rows(TOP, text)), "partition routed rows")
    for _, pd, n, launches, waits, tx, rx, _ in number_rows(GDN, text):
        add("gdn", n, launches, waits, tx, rx, pd)
    for _, _, pd, _, tx, rx in number_rows(PATTERN, text):
        add("hc_shared", 1, 6, 1, tx, rx, pd)
    for _, n, _, _, panels, launches, _ in number_rows(CALL, text):
        add("qsa_direct", n, launches, panels, TX*panels, RX*panels, 0)
    check(ops["qsa_direct"]["waits"] == text.count("K46 ordered_qsa "), "partition ordered waits")
    for _ in range(text.count("K44 head ns=")):
        add("q6_head", 1, 4, 2, 16384, 993280)
    binds = number_rows(r"(?m)^K54 bind pd=([01]) images=3 bytes=18240 ns=(\d+)$", text)
    totals = {key: sum(op[key] for op in ops.values()) for key in ("launches", "waits", "h2d", "d2h")}
    state = number_rows(r"K46GDN state layer=\d+ pd=[01] rows=\d+ hit=(\d+) saved_h2d=(\d+)", text)
    by_pd = [sum(op["launches_by_pd"][pd] for op in ops.values()) for pd in range(2)]
    return dict(totals, k52=overlap52(text, actual), launches_by_pd=by_pd, ops=ops, widths=widths, qsa_fallback_rows=sum(int(r[1]) for r in FALLBACK.findall(text)),
                gdn_cache_hits=sum(hit for hit, _ in state), gdn_saved_h2d=sum(tx for _, tx in state),
                lazy_bind=dict(domains=[pd for pd, _ in binds], ns_by_pd=dict(binds),
                               code_h2d_bytes=18240*len(binds), code_d2h_bytes=18240*len(binds)))


def partition(log, global_ledger, root):
    raw = (root / "service/llama-server.log").read_bytes()
    def decode(blob):
        return blob.decode("utf-8", errors="replace").replace("\r\n", "\n")
    check(decode(raw) == log.replace("\r\n", "\n"), "raw engine log identity")
    from ordered_prompts import NATURAL, NATURAL_IDS, REPEAT, measure, ids_in_range
    measurements = json.loads((root / "measurements.json").read_bytes())
    check(measurements["diagnostic"] == "ordered-repeat-and-natural-raw" and
          set(measurements["cases"]) == {"repeat-1", "natural-1"}, "request measurements scope")
    token_request = json.loads((root / "tokenizer/request.json").read_bytes())
    natural = json.loads((root / "tokenizer/response.raw.json").read_bytes())["tokens"]
    check(token_request == dict(content=NATURAL, add_special=False, parse_special=False) and
          ids_in_range(natural, 46, 46) and natural == NATURAL_IDS, "ordinary tokenizer receipt")
    previous, prior_time = 0, -1
    ranges = []
    receipts = []
    for case, ids in (("repeat-1", REPEAT), ("natural-1", natural)):
        directory = root / "cases" / case
        marker = json.loads((directory / "boundary.json").read_bytes())
        request = json.loads((directory / "request.json").read_bytes())
        response = json.loads((directory / "response.raw.json").read_bytes())
        check(request == dict(prompt=ids, n_predict=2, cache_prompt=False, stream=False,
                              return_tokens=True, temperature=0, seed=42), "request payload")
        a, b = marker["log_start"], marker["log_end"]
        start, end = marker["start_ns"], marker["end_ns"]
        check(all(type(x) is int for x in (a, b, start, end)) and
              previous <= a < b <= len(raw) and prior_time < start < end, "request boundary order")
        for part, offset in (("start", a), ("end", b)):
            prefix = raw[:offset]
            check((not prefix or prefix.endswith(b"\n")) and
                  sha256(prefix).hexdigest() == marker["log_"+part+"_sha256"], "request boundary prefix")
        observed = measure(response, ids)
        observed["wall_ms"] = (end-start)/1e6
        check(observed == measurements["cases"][case], "request measurement receipt")
        section = decode(raw[a:b])
        # A real prefill may issue several graphs (e.g. 56+4).
        chunks = [n for l, _, n, *_ in number_rows(GDN, section) if l == 0]
        check(len(chunks) >= 2 and chunks[-1] == 1 and sum(chunks[:-1]) == len(ids)
              and all(1 <= n <= 64 for n in chunks), "request prefill and decode geometry")
        observed = dict(observed, prefill_chunks=chunks[:-1], decode_rows=chunks[-1])
        ranges.append((a, b))
        receipts.append(dict(boundary=marker, measurement=observed))
        previous, prior_time = b, end
    (a, b), (c, d) = ranges
    startup = ledger(decode(raw[:a]))
    requests = {"stable64": ledger(decode(raw[a:b]), required=True),
                "ordinary": ledger(decode(raw[c:d]), required=True)}
    for request, receipt in zip(requests.values(), receipts):
        request.update(receipt)
    empty = [ledger(decode(raw[b:c])), ledger(decode(raw[d:]))]
    check(all(not s["launches"] and not s["lazy_bind"]["domains"] and not s["qsa_fallback_rows"] for s in empty),
          "unattributed post-start operations")
    buckets = [startup, *requests.values()]
    for raw, total in (("launches", "submissions"), ("waits", "waits"), ("h2d", "hot_h2d"), ("d2h", "hot_d2h")):
        check(sum(s[raw] for s in buckets) == global_ledger[total], "partition total "+raw)
    check([sum(s["launches_by_pd"][pd] for s in buckets) for pd in range(2)] ==
          list(map(sum, global_ledger["queues"])), "partition domain queues")
    for key in ("m4", "m8", "m16", "m32"):
        check(sum(s["widths"][key] for s in buckets) == global_ledger[key], "partition total "+key)
    for key in ("code_h2d_bytes", "code_d2h_bytes"):
        check(sum(s["lazy_bind"][key] for s in buckets) == global_ledger["lazy_bind"][key], "partition "+key)
    return dict(startup=startup, requests=requests)


def compose(account, *, root=Path("run")):
    def enriched(base, log, delta, layers, mode, pds):
        result = account(base, log, delta, layers, mode, pds)
        return dict(result, request_ledger=partition(log, result, root))
    return enriched




