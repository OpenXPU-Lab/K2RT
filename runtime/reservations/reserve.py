"""Cooperative card reservations for pool pairs and inspected model commands."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import sqlite3
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

BDF = "0000:01:00.0"
DB = Path("/var/lib/k2rt") / BDF / "reservations.sqlite3"
PINS = {
    "k2rt-pool": "8b10c42092b6e3d780a74c13fd24bbfdfed3d64553a2a5c0eb14bd4fa71fdf45",
    "libk2rt.so": "6725aba9adeb28a1de4dff75b8a90b18a3980b43aab8a0cdc8b52618fffb13e8",
    "pair.py": "feed4df15400c62904cb7cd7e134bff64c05e2e37d6ffd4fb7da3d8ab839252d",
    "libxpurt.so.1": "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0",
}


class Denied(ValueError):
    """No worker may be started for this request."""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sdk_root():
    root = PurePosixPath(os.environ.get("K2RT_SDK_ROOT", ""))
    require(root.is_absolute(), "set K2RT_SDK_ROOT to the absolute Linux SDK path")
    return root


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path):
    data = path.read_bytes()
    require(sha(data) == PINS[path.name], "unverified " + path.name)
    return data


def _pair():
    # Load only the exact bytes checked above. Avoid sys.path / pyc ambiguity.
    path = Path(__file__).resolve().parents[1] / "pool/pair.py"
    module = ModuleType("pool_pair")
    exec(compile(pinned(path), str(path), "exec"), module.__dict__)
    return module


def _size(n):
    return type(n) is int and 0 < n < 2**63


def _vector(values):
    require(type(values) is dict and values and all(
        type(pd) is int and 0 <= pd < 2**31 and _size(size)
        for pd, size in values.items()), "invalid PD or byte count")
    return dict(values)


def _decode(data):
    return _vector({int(pd): n for pd, n in json.loads(data).items()})


class Ledger:
    """One persistent local SQLite file per physical card. No timeout reclamation."""

    def __init__(self, path, *, bdf=BDF):
        require(type(bdf) is str and re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", bdf),
                "expected canonical PCI BDF")
        self.bdf = bdf
        self.path = Path(path).absolute()

    @contextmanager
    def _transaction(self):
        # mode=rw stops an accidental restart from silently creating an empty ledger.
        db = sqlite3.connect(self.path.as_uri()+"?mode=rw", uri=True,
                             timeout=20, isolation_level=None)
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()  # Uncommitted changes roll back on every error.

    def initialize(self, card, limits):
        limits = _vector(limits)
        require(_size(card) and card <= sum(limits.values()), "invalid card quota")
        # Explicit one-time provisioning. Even partial initialization fails closed.
        self.path.touch(mode=0o600, exist_ok=False)
        with self._transaction() as db:
            db.execute("CREATE TABLE policy (bdf TEXT PRIMARY KEY, card INTEGER, limits TEXT)")
            db.execute("INSERT INTO policy VALUES (?,?,?)", (self.bdf, card, json.dumps(limits)))
            db.execute("""CREATE TABLE jobs (
                request TEXT PRIMARY KEY, token_hash TEXT UNIQUE NOT NULL, pid INTEGER NOT NULL,
                created_ns INTEGER NOT NULL, charges TEXT NOT NULL, proof TEXT, finished_ns INTEGER,
                CHECK ((proof IS NULL) = (finished_ns IS NULL)))""")

    def _state(self, db):
        (bdf, card, limits), = db.execute("SELECT * FROM policy").fetchall()
        limits = _decode(limits)
        require(bdf == self.bdf and _size(card) and card <= sum(limits.values()), "wrong policy")
        held = dict.fromkeys(limits, 0)
        active = []
        for request, pid, created, charges in db.execute(
                "SELECT request,pid,created_ns,charges FROM jobs WHERE proof IS NULL ORDER BY request"):
            charges = _decode(charges)
            for pd, n in charges.items():
                held[pd] += n
            active.append(dict(request=request, launcher_pid=pid, created_ns=created, charges=charges))
        require(sum(held.values()) <= card and all(n <= limits[pd] for pd,n in held.items()),
                "invalid ledger")
        return dict(bdf=bdf, card=card, limits=limits, held=held,
                    total=sum(held.values()), active=active)

    def status(self):
        with self._transaction() as db:
            return self._state(db)

    def reserve(self, request, charges):
        return self._reserve(request, charges, exclusive=False)[0]

    def _reserve(self, request, charges, *, exclusive):
        require(type(request) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,96}", request),
                "invalid request ID")
        charges = _vector(charges)
        token = secrets.token_bytes(32)
        with self._transaction() as db:
            state = self._state(db)
            if db.execute("SELECT 1 FROM jobs WHERE request=?", (request,)).fetchone():
                raise Denied("duplicate request")
            if state["total"] + sum(charges.values()) > state["card"]:
                raise Denied("card quota")
            for pd, n in charges.items():
                if pd not in state["limits"] or state["held"][pd]+n > state["limits"][pd]:
                    raise Denied("PD %d quota" % pd)
            if exclusive:
                if state["total"]:
                    raise Denied("card in use")
                # Fill the remaining policy quota in the same transaction.
                # Old clients see a full card without a database migration.
                # These are admission holds, not device allocations.
                left = state["card"] - sum(charges.values())
                for pd, limit in sorted(state["limits"].items()):
                    extra = min(left, limit - charges.get(pd, 0))
                    if extra:
                        charges[pd] = charges.get(pd, 0) + extra
                        left -= extra
                require(not left, "inconsistent quota")
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,NULL,NULL)",
                       (request, sha(token), os.getpid(), time.time_ns(), json.dumps(charges)))
        return token, charges

    def _finish(self, request, token, charges, raw):
        with self._transaction() as db:
            self._state(db)
            changed = db.execute("""UPDATE jobs SET proof=?,finished_ns=?
                 WHERE request=? AND token_hash=? AND pid=? AND charges=? AND proof IS NULL""",
                 (raw, time.time_ns(), request, sha(token), os.getpid(), json.dumps(charges)))
            require(changed.rowcount == 1, "reservation identity changed")


def run_model(ledger, request, invocation, limits, *, page_bytes, limit_pages,
              margin_pages, inspect_free, run_checked, **binding):
    """Admit one inspected PD0 command under the controller's physical lock.

    The trusted controller supplies the approved whole-process limit, samples
    free pages and monitors the real process through drain and exit. It alone
    verifies identities, output and health. This function never spawns, retries
    or grants device permission. Unproved retirement leaves the charge held.
    """
    from compiler.kl1_model_routes import bind_command
    from compiler.portfolio import digest, pin

    require(ledger.bdf == binding.get("bdf") and callable(inspect_free)
            and callable(run_checked), "wrong card or missing controller")
    require(all(map(_size, (page_bytes, limit_pages, margin_pages))) and
            not page_bytes & (page_bytes - 1), "invalid page policy")
    require(binding.get("masks") is None, "retired Stack trial masks")
    ticket, argv, env = bind_command(invocation, limits, **binding)
    binding_sha256 = ticket["binding_sha256"]
    bundle_digest = ticket["bundle_digest"]
    policy = ticket["policy"]
    cold_owner_required = ticket["cold_owner_required"]
    require(pin(binding_sha256) and pin(bundle_digest) and
            bundle_digest == sha(binding["bundle"]) == binding["installed"]["bundle.json"] and
            ticket["command_sha256"] == digest([
                binding_sha256, binding["inspection"], binding["observed"], argv, env]),
            "Stack ticket does not bind the inspected command and bundle")
    require(type(cold_owner_required) is bool and policy is None,
            "invalid Stack owner policy")
    pool = (ticket["arena"] + page_bytes - 1) // page_bytes
    total = limit_pages * page_bytes
    require(pool < limit_pages and total <= limits.budget[0],
            "include external provider memory within the compiler budget")
    command = dict(request=request, command_sha256=ticket["command_sha256"],
                   binding_sha256=binding_sha256, bundle_digest=bundle_digest,
                   policy=None, cold_owner_required=cold_owner_required,
                   bdf=ledger.bdf, pd=0, page_bytes=page_bytes, pool_pages=pool,
                   limit_pages=limit_pages, margin_pages=margin_pages)
    return _run_model_command(ledger, command, argv, env, inspect_free, run_checked)


def run_ggml(ledger, request, *, bdf, command_sha256, argv, env, invocation, binding,
             installed, page_bytes, limit_pages, margin_pages, inspect_free, run_checked, catalog=None):
    """Reserve a controller-bound plain GGML process at its full approved cap."""
    from compiler.kl1_model_routes import bind_standard_command

    require(ledger.bdf == bdf and callable(inspect_free) and callable(run_checked),
            "wrong card or missing controller")
    require(all(map(_size, (page_bytes, limit_pages, margin_pages))) and
            not page_bytes & (page_bytes - 1), "invalid page policy")
    signed, approved_argv, approved_env = bind_standard_command(
        invocation, binding=binding, approved_sha256=command_sha256, installed=installed, catalog=catalog)
    require(type(argv) is tuple and type(env) is dict and argv==approved_argv and env==approved_env
            and all(type(signed[key]) is type(value) and signed[key]==value for key,value in (
                ("request", request), ("card", bdf), ("pd", 0), ("page_bytes", page_bytes),
                ("limit_pages", limit_pages), ("margin_pages", margin_pages))),
            "GGML reservation or runtime command differs from approval")
    command = dict(request=request, command_sha256=command_sha256, bdf=bdf, pd=0,
                   page_bytes=page_bytes, limit_pages=limit_pages, margin_pages=margin_pages)
    if catalog is not None:
        command["catalog"] = signed["catalog"]
    return _run_model_command(ledger, command, approved_argv, approved_env, inspect_free, run_checked)


def _run_model_command(ledger, command, argv, env, inspect_free, run_checked):
    from compiler.portfolio import pin

    request, limit_pages, margin_pages = (command[k] for k in
                                          ("request", "limit_pages", "margin_pages"))
    total = limit_pages * command["page_bytes"]
    token, charges = ledger._reserve(request, {0:total}, exclusive=True)
    try:
        free = inspect_free()
        require(_size(free) and free >= limit_pages + margin_pages, "insufficient free HBM")
    except BaseException as error:
        ledger._finish(request, token, charges, json.dumps(
            dict(outcome="never_started", command=command, error=type(error).__name__)))
        raise
    # From this point even an exception before a PID is returned is ambiguous.
    proof = run_checked(deepcopy(command), argv, env)
    require(type(proof) is dict and proof.get("request") == request and
            proof.get("command_sha256") == command["command_sha256"] and
            type(proof.get("rc")) is int and proof["rc"] == 0 and
            proof.get("closed") is True and proof.get("idle") is True and
            pin(proof.get("receipt_sha256")), "unconfirmed model retirement")
    record = dict(outcome="verified", command=command, charges=charges,
                  free_pages=free, receipt_sha256=proof["receipt_sha256"])
    ledger._finish(request, token, charges, json.dumps(record, sort_keys=True))
    return record


def verify(root):
    """Read-only replay, deliberately independent of any ledger or release operation."""
    raw = ["admission.json"] + ["pool-pd%d/%s" % (pd, name) for pd in (0, 1)
                               for name in ("result.json", "xre.csv", "stderr.log")]
    hashes = {name: sha((root/name).read_bytes()) for name in raw}
    expected_loader = f"XPURT {sdk_root() / 'xre/so/libxpurt.so.1'} loaded\n".encode("ascii")
    for pd in (0, 1):
        require((root/("pool-pd%d/stderr.log" % pd)).read_bytes() == expected_loader,
                "unexpected SDK loader or worker diagnostics")
    result = _pair().verify(root)
    require(all(sha((root/name).read_bytes()) == h for name, h in hashes.items()),
            "records changed during replay")
    return dict(result=result, sha256=hashes)


def _preflight(worker):
    require(sys.platform == "linux" and worker.name == "k2rt-pool", "KL1 Linux worker only")
    pci = Path("/sys/bus/pci/devices") / BDF
    require((pci/"vendor").read_text().strip() == "0x1d22"
            and (pci/"device").read_text().strip() == "0x3684"
            and (pci/"driver").resolve(strict=True).name == "kunlun", "unverified PCI endpoint")
    sdk = Path(sdk_root())
    for path in (worker, worker.with_name("libk2rt.so"), sdk/"xre/so/libxpurt.so.1"):
        pinned(path)
    require(not (sdk/"xre/so/libk2rt.so").exists() and
            not (sdk/"xdnn/so/libk2rt.so").exists(), "runtime shadowed")


def _spawn(argv, **kw):
    # Preserve only the reviewed loader path. No inherited LD_PRELOAD, mock SDK or fault flags.
    sdk = sdk_root()
    env = dict(PATH="/usr/local/bin:/usr/bin:/bin", HOME=os.path.expanduser("~"), LC_ALL="C",
               LD_LIBRARY_PATH=f"{sdk / 'xre/so'}:{sdk / 'xdnn/so'}")
    return subprocess.Popen(argv, env=env, **kw)


def run(ledger, request, worker):
    require(ledger.bdf == BDF, "unsupported worker BDF")
    worker = Path(worker).resolve()
    _preflight(worker)
    pair = _pair()
    charges = {0: pair.CAP, 1: pair.CAP}
    pids = []
    attempted = False

    def observe(argv, **kw):
        nonlocal attempted
        require(len(pids) < 2 and argv == [str(worker), str(len(pids))], "unexpected rank")
        attempted = True  # Set before the call, even if Popen raises without returning a PID.
        child = _spawn(argv, **kw)
        pids.append(child.pid)
        return child

    pair.subprocess = SimpleNamespace(Popen=observe, PIPE=subprocess.PIPE)
    token = ledger.reserve(request, charges)
    try:
        root = ledger.path.parent / ("run-" + sha(token))
        root.mkdir(mode=0o700)
        live = pair.run(root, worker)
    except BaseException as error:
        if not attempted:
            ledger._finish(request, token, charges, json.dumps(
                dict(outcome="never_started", error=type(error).__name__)))
        raise
    proof = verify(root)
    require(proof["result"] == live and len(set(pids)) == 2 and
            [row["pid"] for row in live["ranks"]] == pids, "proof does not match live workers")
    receipt = dict(outcome="verified", request=request, bdf=BDF, charges=charges, directory=str(root),
                   child_pids=pids, proof=proof)
    raw = json.dumps(receipt, sort_keys=True)
    with (root/"receipt.json").open("x", encoding="utf-8") as file:
        file.write(raw+"\n")
        file.flush()
        os.fsync(file.fileno())
    ledger._finish(request, token, charges, raw)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    init = actions.add_parser("init")
    for name in ("card", "pd0", "pd1"):
        init.add_argument("--"+name, type=int, required=True)
    actions.add_parser("status")
    launch = actions.add_parser("run")
    launch.add_argument("request")
    launch.add_argument("worker", type=Path)
    actions.add_parser("verify").add_argument("directory", type=Path)
    args = parser.parse_args()
    ledger = Ledger(DB)
    if args.action == "init":
        ledger.initialize(args.card, {0: args.pd0, 1: args.pd1})
    if args.action == "run":
        result = run(ledger, args.request, args.worker)
    elif args.action == "verify":
        result = verify(args.directory)
    else:
        result = ledger.status()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
