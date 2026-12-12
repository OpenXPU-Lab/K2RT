"""Single guarded case. A local test ledger is never a production coordinator."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import reserve as r

CAP = 4 << 20
PAIR = {0: CAP, 1: CAP}


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, sort_keys=True)
        file.write("\n")


def _rival_command(worker):
    return [sys.executable, "-B", "-S", str(Path(__file__).resolve()), "--rival", str(worker)]


def contend(base, worker):
    ledger = r.Ledger(base/"ledger.sqlite3")
    attempts = 0

    def forbidden(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("contender reached worker creation")

    original, r._spawn = r._spawn, forbidden
    try:
        try:
            r.run(ledger, "challenger", worker)
        except r.Denied as exc:
            r.require(str(exc) == "card quota" and attempts == 0, "unexpected refusal")
            write(base/"denied.json", dict(pid=os.getpid(), reason=str(exc),
                                           attempts=attempts, state=ledger.status()))
        else:
            raise RuntimeError("second pair admitted")
    finally:
        r._spawn = original


def exercise(case, worker):
    worker = worker.resolve(strict=False)
    base = case/"reservations"
    base.mkdir(mode=0o700)
    ledger = r.Ledger(base/"ledger.sqlite3")
    ledger.initialize(2*CAP, PAIR)
    original = r._spawn
    started = []

    def gate(argv, **kw):
        if not started:
            # The winner has committed its full charge but has not started either rank.
            before = ledger.status()
            r.require(before["held"] == PAIR and before["total"] == 2*CAP, "first charge")
            peer = subprocess.Popen(_rival_command(worker), cwd=base, stdin=subprocess.DEVNULL)
            r.require(peer.wait() == 0, "competitor exited abnormally")
            denied = json.loads((base/"denied.json").read_bytes())
            r.require(denied == dict(pid=peer.pid, reason="card quota", attempts=0,
                      state=json.loads(json.dumps(before))) and ledger.status() == before,
                      "missing pre-spawn denial")
            write(base/"gate.json", dict(winner=os.getpid(), challenger=peer.pid, state=before))
        child = original(argv, **kw)
        started.append(child.pid)
        return child

    r._spawn = gate
    try:
        receipt = r.run(ledger, "winner", worker)
    finally:
        r._spawn = original
    r.require(started == receipt["child_pids"] and ledger.status()["total"] == 0, "final charge")
    write(base/"final.json", dict(launched=started, state=ledger.status()))
    return verify(case)


def verify(case):
    base = case/"reservations"
    gate, denied, final = [json.loads((base/name).read_bytes())
                           for name in ("gate.json", "denied.json", "final.json")]
    path = base/"ledger.sqlite3"
    r.require(path.is_file() and not list(base.glob("ledger.sqlite3-*")), "unsettled ledger")
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
    try:
        r.require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "ledger integrity")
        state = r.Ledger(path)._state(db)
        (key, digest, pid, created, charges, raw, finished), = db.execute(
            "SELECT request,token_hash,pid,created_ns,charges,proof,finished_ns FROM jobs").fetchall()
    finally:
        db.close()
    amounts = {"0": CAP, "1": CAP}
    empty = dict(bdf=r.BDF, card=2*CAP, limits=amounts, held={"0": 0, "1": 0}, total=0, active=[])
    active = dict(empty, total=2*CAP, held=amounts,
                  active=[dict(request="winner", launcher_pid=pid, created_ns=created, charges=amounts)])
    r.require(key == "winner" and json.loads(charges) == amounts and type(pid) is int and pid > 0
              and type(created) is int and type(finished) is int and 0 < created <= finished
              and json.loads(json.dumps(state)) == empty and final["state"] == empty, "ledger state")
    r.require(type(denied["pid"]) is int and denied["pid"] > 0 and pid != denied["pid"]
              and gate == dict(winner=pid, challenger=denied["pid"], state=active)
              and denied == dict(pid=denied["pid"], state=active, attempts=0, reason="card quota"),
              "contender identity or pre-spawn gate")
    run, = base.glob("run-*")
    receipt = json.loads(raw)
    proof = r.verify(run)
    ranks = proof["result"]["ranks"]
    pids = [rank["pid"] for rank in ranks]
    r.require(run.name == "run-"+digest and Path(receipt["directory"]).name == run.name
              and receipt == json.loads((run/"receipt.json").read_bytes())
              and receipt == dict(outcome="verified", request="winner", bdf=r.BDF,
                                  charges=amounts, directory=receipt["directory"],
                                  child_pids=pids, proof=proof)
              and final["launched"] == pids and len(set(pids)) == 2, "live pair receipt")
    return dict(status="PASS_RESERVATIONS", bdf=r.BDF, winner_pid=pid,
                denied_pid=denied["pid"], denied_worker_starts=denied["attempts"],
                held_before=active["total"], held_after=empty["total"], ledger_sha256=r.sha(path.read_bytes()),
                sdk_frees=proof["result"]["final_sdk_frees"], ranks=ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--rival", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("worker", type=Path, nargs="?")
    args = parser.parse_args()
    if sum(x is not None for x in (args.verify, args.rival, args.worker)) != 1:
        parser.error("supply worker or --verify CASE_DIR")
    if args.rival:
        contend(Path.cwd(), args.rival)
        return
    result = verify(args.verify) if args.verify else exercise(Path.cwd(), args.worker)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
