# SPDX-License-Identifier: Apache-2.0
"""Offline checks. Pass an optional original joint evidence directory."""
import json
import re
import sys
from pathlib import Path

from joint_account import account


def fixture(rows, domains):
    layers = [7, 23]
    log = ["K43 resident_wsd=1 other_hbm=0", *(["K41 pool="] * 27)]
    launches = [2, 2]
    waits, tx, rx = 2, 16384, 993280
    bind = "K54 bind pd={} images=3 bytes=18240 ns=712"
    for pd, layer in enumerate(layers):
        g32 = int(pd in domains)
        log += [f"K2RT41 event=top8 seq={pd} layer={layer} status=0 valid=1 abi_us=1 rows={rows}",
                f"K46 routes layer={layer} rows={rows} groups={g32} g4=0 g8=0 g16=0 g32={g32}"]
        if g32:
            log.append(bind.format(pd))
        first = 0
        while first < rows:
            group = g32 if first == 0 else 0
            n = 32 if group else min(16, rows-first)
            issued = n*36-92*group
            log.append(f"K46 batch layer={layer} pd={pd} rows={n} groups={group} launches={issued} waits=4 status=0 first={first} g4=0 g8=0 g16=0 g32={group} ns=1 h2d={n*8256} d2h={n*60736} h_repair_h2d=0 x_zero_words=0 h_zero_words=0 dispatch=0 invalid_h_rows=0 retire=0 ")
            first += n
            launches[pd] += issued
            waits += 4
            tx += n*8256
            rx += n*60736
    log += ["K44 head ns=1", "K2RT44 event=head status=0 "]
    counts = [9,12,9,12,10,9,12,11,11,10,11,11,11,11,11,11,11,11,10,10,10,12,12,13,13,12,11,11,12,9]
    sizes = [4096,4608,4096,4608,4096,4096,5120,4608,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,5120,4608,5632,5632,4608,4608,4608,4608,4096]
    for layer, count, size in zip((l for l in range(40) if l%4 != 3), counts, sizes):
        pd = int(layer >= 22)
        amount = 2195456 + rows*(8192+size)
        log += [f"K46GDN layer={layer} pd={pd} rows={rows} launches={rows*count} waits={rows} h2d={amount} d2h={amount} wall_ns=1",
                f"K46 gdn_graph layer={layer} rows={rows} status=0 abi_us=1",
                f"K46GDN state layer={layer} pd={pd} rows={rows} hit=0 saved_h2d=0"]
        launches[pd] += rows*count
        waits += rows
        tx += amount
        rx += amount
    log += ["K41 ready allocations=0 bindings=0 h2d_pd0=1 h2d_pd1=2 d2h=3",
            f"K41 before_close report_rc=0 attempts={sum(launches)} h2d={tx+3} d2h={rx+3} pending=0 ambiguous=0",
            f"K41 closed=1 rc=0 pd0={rows} pd1={rows} launches={sum(launches)} waits={waits}"]
    return "\n".join(log)+"\n", [[n, 0, 0, 0, 0, 0, 0, 0] for n in launches], layers


def reject(log, delta, layers, reason):
    try:
        account(log, delta, layers)
    except ValueError as exc:
        assert str(exc) == reason, exc
    else:
        raise AssertionError(reason)


for rows, domains in ((4096, (0, 1)), (65, (1,)), (33, (0,)), (32, ())):
    log, delta, layers = fixture(rows, domains)
    out = account(log, delta, layers)
    assert out["rows"] == [rows, rows]
    assert out["m32"] == len(domains)
    assert out["lazy_bind"]["domains"] == list(domains)
    assert out["lazy_bind"]["code_h2d_bytes"] == out["lazy_bind"]["code_d2h_bytes"] == 18240*len(domains)

log, delta, layers = fixture(65, (1,))
bind = "K54 bind pd=1 images=3 bytes=18240 ns=712\n"
reject(log.replace(bind, ""), delta, layers, "bind domains")
reject(log.replace(bind, bind+bind), delta, layers, "duplicate bind")
reject(log.replace(bind, "")+bind, delta, layers, "late bind")
reject(log.replace(bind, bind.replace("pd=1", "pd=0")), delta, layers, "bind domains")
reject(log.replace("bytes=18240", "bytes=18241"), delta, layers, "K54 bind ")
reject(log.replace(" launches=1060 ", " launches=1061 ", 1), delta, layers, "dispatch")
reject(log.replace("saved_h2d=0", "saved_h2d=1", 1), delta, layers, "state reuse")
bad_delta = [delta[0][:], delta[1][:]]
bad_delta[1][0] -= 1
reject(log, bad_delta, layers, "queues")
reject(re.sub(r"(before_close .*? h2d=)(\d+)", lambda m: m[1]+str(int(m[2])+18240),log), delta, layers, "traffic")

if len(sys.argv) > 1:
    root = Path(sys.argv[1])
    text = (root/"run/service/llama-server.log").read_text(errors="replace")
    out = account(text, json.loads((root/"delta.json").read_bytes()),
                  json.loads((root/"task.json").read_bytes())["layers"], legacy=True)
    assert not out["m32"] and not out["lazy_bind"]["domains"]
    print("original replay:", out["rows"], out["submissions"], out["waits"])

print("M32, lazy binding, GDN state reuse and physical counter tests passed")
