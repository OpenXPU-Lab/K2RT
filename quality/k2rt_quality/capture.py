# SPDX-License-Identifier: Apache-2.0
"""Linux controller only. Bounded, sequential Mini F16 to Q4 CPU collection."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from threading import Event
import time

from . import mini, positions, precision
from .positions import unique, no_constant
from .cpu import printed_ppl
from .integrity import document, require, sha
from .mini import SHAPE, TOOLS, encode

KIT = "7ca810df94dd0882a9d7519d232c31c7879c8130f930acf1a835ce6df1e5b627"
ARGS = ("--no-escape", "-c", "512", "-b", "512", "-ub", "512", "-t", "4", "-tb", "4",
        "-ctk", "f16", "-ctv", "f16", "-fa", "on", "--no-warmup",
        "-ngl", "0", "-dev", "none", "--no-op-offload", "--no-kv-offload")
CORE = ("libllama-common.so.0", "libllama.so.0", "libggml.so.0",
        "libggml-base.so.0", "libggml-cpu.so.0", "libggml-kunlun.so.0", "libkunlunk200.so.0")
RESERVE = 30 * 1024 ** 3
LOG_LIMIT = 4 * 1024 ** 2
MAGIC = b"WIK57v1\n"
END = b"WIK57OK\n"


def schedule(firsts):
    require(1 <= len(firsts) <= 4 and len(firsts)==len(set(firsts)), "1 to 4 distinct starts")
    require(all(type(i) is int and i in precision.STARTS for i in firsts), "off-grid start")
    return [mini.dimensions(i,False) for i in firsts]


def pin(path, expected):
    require(positions.hash_file(path)==expected, "input digest mismatch: "+path.name)


def loader(exe, capture, lib, env, sdk):
    resolved = {}
    for target in (exe, capture):
        check = subprocess.run(["ldd", "-r", target], check=True, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45).stdout
        require(b"not found" not in check and b"undefined symbol" not in check, "unresolved ELF dependency")
        for name, actual in re.findall(rb"^\s*(\S+)\s+=>\s+(/\S+)\s+\(", check, flags=re.M):
            name = name.decode("ascii")
            path = Path(os.fsdecode(actual)).resolve(strict=True)
            require(resolved.setdefault(name, path) == path, "loader alias differs between executable and capture")
    for name in CORE:
        require(resolved.get(name) == (lib / name).resolve(strict=True), f"runtime library drift: {name}")
    require(resolved.get(capture.name) == capture.resolve(strict=True), "wrong capture library loaded")
    for name in ("libxpurt.so.1", "libxpuapi.so"):
        require(name in resolved and any(resolved[name].is_relative_to(d) for d in sdk),
                f"loader dependency is outside explicit SDK mounts: {name}")
    return {name: positions.hash_file(path) for name, path in sorted(resolved.items())}


def captured_process(cmd, *, directory, home, env, timeout, cancelled):
    start = time.monotonic()
    with (directory / "out.log").open("xb") as out, (directory / "err.log").open("xb") as err:
        with subprocess.Popen(cmd, cwd=home, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                with selectors.DefaultSelector() as multiplex:
                    multiplex.register(process.stdout, selectors.EVENT_READ, out)
                    multiplex.register(process.stderr, selectors.EVENT_READ, err)
                    while multiplex.get_map():
                        remaining = timeout - (time.monotonic() - start)
                        if cancelled.is_set():
                            raise InterruptedError("capture cancelled")
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(cmd[0], timeout)
                        ready = multiplex.select(min(remaining, .25))
                        for key, _ in ready:
                            data = os.read(key.fd, 65536)
                            if data:
                                require(key.data.tell() + len(data) <= LOG_LIMIT, "upstream log exceeded its cap")
                                key.data.write(data)
                            else:
                                multiplex.unregister(key.fileobj)
                while process.poll() is None:
                    if cancelled.is_set():
                        raise InterruptedError("capture cancelled")
                    remaining = timeout - (time.monotonic() - start)
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(cmd[0], timeout)
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=min(.25,remaining))
                rc = process.returncode
                if rc:
                    raise subprocess.CalledProcessError(rc, cmd[0])
            finally:
                if process.poll() is None:
                    process.kill()
    return time.monotonic() - start


@dataclass(frozen=True)
class Reference:
    shape: object
    first: int
    count: int

    def shape_fields(self, first):
        require(first == self.first, "wrong stream shard")
        return {"first": first, "n": self.count, "sequence": self.shape.sequence,
                "meta": hashlib.sha256(self.shape.meta(first, self.count)).hexdigest(),
                "bytes": self.count * 255 * self.shape.vocab * 4}


def exact(file, size):
    payload = file.read(size)
    require(len(payload) == size, "truncated score stream")
    return payload


class Frame:
    def __init__(self, file, reference, first):
        self.file = file
        self.reference = reference
        self.identity = reference.shape_fields(first)
        self.meta = reference.shape.meta(first, self.identity["n"])
        self.left = 255*self.identity["n"]
        require(exact(file, len(MAGIC)) == MAGIC, "wrong stream magic")
        require(file.readline(256) == self.meta, "wrong stream metadata or shard boundary")
        self.sequence = exact(file, reference.shape.tokens*4)
        require(hashlib.sha256(self.sequence).hexdigest() == self.identity["sequence"], "wrong token sequence")
        self.hash = hashlib.sha256()

    def read_rows(self, n=1):
        require(0 < n <= self.left, "score stream row overrun")
        raw = exact(self.file, 4*self.reference.shape.vocab*n)
        self.hash.update(raw)
        self.left -= n
        return raw

    def finish(self):
        require(self.left == 0 and exact(self.file, len(END)) == END, "missing score stream completion")
        require(not self.file.read(1), "excess score stream bytes")
        return {**self.identity, "score": self.hash.hexdigest()}


def copy_pipe(selector, fd, data, timeout):
    view = memoryview(data)
    while view:
        require(selector.select(timeout), "paired reducer input timed out")
        try:
            sent = os.write(fd, view)
        except BlockingIOError:
            continue
        require(sent > 0, "paired reducer stopped reading")
        view = view[sent:]


def emit_pair(frame, raw_q4, q4_sequence, emit):
    require(frame.sequence == q4_sequence, "F16 and Q4 token sequence differs")
    q4_sha = hashlib.sha256()
    emit(frame.meta)
    emit(frame.sequence)
    row_bytes = frame.reference.shape.vocab * 4
    while frame.left:
        q4 = raw_q4.read(row_bytes)
        require(len(q4) == row_bytes, "Q4 spool is truncated")
        q4_sha.update(q4)
        emit(frame.read_rows())
        emit(q4)
    require(not raw_q4.read(1), "extra Q4 score bytes")
    return frame.finish(), q4_sha.hexdigest()


def release_cache(path):
    if hasattr(os, "posix_fadvise"):
        with suppress(OSError), path.open("rb") as source:
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@contextmanager
def stream_socket(path, timeout):
    require(len(os.fsencode(path)) < 108, "Unix socket path is too long")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        os.chmod(path, 0o600)
        listener.listen(1)
        listener.settimeout(timeout)
        try:
            yield listener
        finally:
            path.unlink()


def accept_stream(listener, producer, timeout):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        listener.settimeout(min(remaining, 0.2))
        try:
            return listener.accept()[0]
        except socket.timeout:
            if producer.done():
                producer.result()
                raise ValueError("F16 exited before connecting its capture stream")
    raise TimeoutError("F16 never connected its capture stream")


def paired_reduce(args, reference, listener, producer, q4_dir, positions, env):
    peer = accept_stream(listener, producer, args.timeout)
    with peer, peer.makefile("rb", buffering=1 << 20) as stream:
        _, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        require(uid == os.geteuid(), "stream sender UID differs")
        peer.settimeout(args.timeout)
        frame = Frame(stream, reference, reference.first)
        with (positions.parent / "reduce.err").open("xb") as err:
            with subprocess.Popen([args.reducer, "--pipe", positions], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=err, env=env) as process:
                try:
                    fd = process.stdin.fileno()
                    os.set_blocking(fd, False)
                    with selectors.DefaultSelector() as select, (q4_dir / "score.f32").open("rb") as q4:
                        select.register(fd, selectors.EVENT_WRITE)
                        f16, q4_sha = emit_pair(frame, q4, (q4_dir / "seq.i32").read_bytes(),
                                                lambda b: copy_pipe(select, fd, b, args.timeout))
                    process.stdin.close()
                    process.stdin = None
                    stdout, _ = process.communicate(timeout=args.timeout)
                    require(process.returncode == 0, "reduce57 refused the paired rows")
                finally:
                    if process.poll() is None:
                        process.kill()
    metrics = json.loads(stdout, object_pairs_hook=unique, parse_constant=no_constant)
    return metrics, f16, q4_sha


def write_new(path, value):
    payload = encode(value)
    with path.open("xb") as stream:
        require(stream.write(payload)==len(payload), "short receipt write")
        stream.flush()
        os.fsync(stream.fileno())


def verify_disk(folder, size):
    require(shutil.disk_usage(folder).free >= size, "30 GiB output reserve")


def startup(args):
    require(sys.platform.startswith("linux") and len(os.sched_getaffinity(0))==4,
            "requires four allowed logical CPUs on Linux")
    require(not any(re.search(r"kunlun|xpu", p.name, re.I) for p in Path("/dev").iterdir()),
            "accelerator exposed")
    require(args.timeout>0 and args.capture.name=="libllama-perplexity-impl.so", "CPU startup")
    for path, key in ((args.q4,precision.MINI["q4"]), (args.f16,precision.F16),
                      (args.corpus,precision.MINI["corpus"]), (args.kit,KIT),
                      (args.capture,TOOLS["capture"]), (args.reducer,TOOLS["reducer"])):
        pin(path,key)
        release_cache(path)


def prepare(args, home):
    subprocess.run(["tar","-xzf",args.kit,"-C",home],check=True,timeout=60,
                   env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"})
    exe = home/"kit/bin/llama-perplexity"
    lib = home/"kit/lib"
    pin(exe,TOOLS["cli"])
    sdk = [p.resolve(strict=True) for p in args.sdk]
    paths = [args.capture.parent,lib,*sdk]
    require(all(p.is_dir() and ":" not in str(p) for p in paths), "library search path")
    env = dict(PATH="/usr/bin:/bin", HOME=str(home), LANG="C.UTF-8",
               LD_LIBRARY_PATH=":".join(map(str,paths)), KUNLUN_PP_W4="0", KUNLUN_PP_W8="0",
               KUNLUN_M1_FA_1024="1", KUNLUN_PP_FA="1", KUNLUN_PP_FAST="1")
    link = loader(exe,args.capture,lib,env,sdk)
    require(sha(encode(link))==precision.LOADER, "loader manifest")
    return home,exe,env,link


def capture_one(args, stage, dims, known, output, spool, progress):
    home, exe, environment, link = stage
    first, n = dims["first"], dims["blocks"]
    require(n==known["blocks"] and first==known["first"], "historical schedule")
    run = dict(**dims, **TOOLS, q4_model=precision.MINI["q4"], f16_model=precision.F16,
               corpus=precision.MINI["corpus"], sequence=SHAPE.sequence, loader=link,
               q4_old_fp32_score=known["score"], protocol=precision.MINI["protocol"])
    write_new(output/"run.json",run)
    env = dict(environment,K2RT_WIKI_BEGIN=str(first))
    cancelled = Event()

    def evaluate(role, model, **transport):
        logs = output/role
        logs.mkdir(mode=0o700)
        cmd = [exe,"-m",model,"-f",args.corpus,*ARGS,"--chunks",str(n)]
        elapsed = captured_process(cmd,directory=logs,home=home,env=dict(env,**transport),
                                   timeout=args.timeout,cancelled=cancelled)
        return dict(upstream_ppl=printed_ppl(logs,n),elapsed_seconds=elapsed)

    progress["stage"] = "q4"
    q4 = evaluate("q4",args.q4,K2RT_WIKI_OUT=str(spool))
    verify_disk(output,RESERVE)
    progress["stage"] = "q4-identity"
    require(positions.ordinary(spool/"meta.txt").read_bytes()==SHAPE.meta(first,n), "Q4 metadata")
    require(positions.hash_file(spool/"seq.i32",dims["q4_sequence_bytes"])==SHAPE.sequence, "Q4 IDs")
    score = positions.hash_file(spool/"score.f32",dims["q4_spool_bytes"])
    release_cache(spool/"score.f32")
    release_cache(args.q4)
    matched = score==known["score"]
    classification = "original_q4_fp32_score_equal" if matched else "distinct_local_q4_score"
    q4.update(score_sha256=score,old_q4_score_matches=matched,classification=classification,
              score_file_retained=False)
    write_new(output/"q4.json",q4)
    progress["stage"] = "f16-stream"
    path = home/"f16.sock"
    table = output/"positions.tsv"
    with stream_socket(path,args.timeout) as listener, ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(evaluate,"f16",args.f16,K2RT_WIKI_STREAM=str(path))
        try:
            stats, frame, consumed = paired_reduce(args,Reference(SHAPE,first,n),listener,
                                                   future,spool,table,env)
            f16 = future.result()
        finally:
            cancelled.set()
    release_cache(args.f16)
    progress["stage"] = "statistics"
    verify_disk(output,RESERVE)
    require(consumed==score, "Q4 spool changed")
    for key,value in SHAPE.summary(first,n).items():
        positions.integer(stats[key],key,value,value)
    positions.validate_metrics(stats,n,SHAPE.vocab)
    blocks = mini.Blocks()
    values, raw, fpin, qpin = positions.read_positions(table,SHAPE,first,n,observe=blocks.observe)
    positions.match_metrics(stats,values)
    f16["score_sha256"] = frame["score"]
    pair = dict(**dims,schema=mini.NEW,classification=classification,q4=q4,f16=f16,
                metrics=mini.summary_metrics(values,n*255),positions_sha256=raw,
                f16_nll_sequence_sha256=fpin,q4_nll_sequence_sha256=qpin,
                cpu_signature_sha256=precision.CPU)
    if blocks.target is not None:
        pair["target"] = blocks.target
    write_new(output/"pair.json",pair)


def verify_output(args, output, first):
    _, report = mini.collect([output],args.history)
    pair, _ = mini.metadata(output/"pair.json")
    q4, _ = mini.metadata(output/"q4.json")
    require(pair["first"]==first and report["covered_shards"]==1, "unexpected shard")
    require(encode(q4)==encode(pair["q4"]), "Q4 record mismatch")
    for role in ("q4","f16"):
        require(printed_ppl(output/role,pair["blocks"])==pair[role]["upstream_ppl"], "PPL log drift")
        require({f.name for f in (output/role).iterdir()}=={"out.log","err.log"}, "unexpected logs")
    require({f.name for f in output.iterdir()} ==
            {"run.json","q4.json","pair.json","positions.tsv","q4","f16","reduce.err"},
            "unexpected permanent artifact")
    require(positions.ordinary(output/"reduce.err").stat().st_size<=LOG_LIMIT, "reducer log size")


def batch(args):
    requests = schedule(args.first)
    history = {r["first"]:r for r in document(args.history,precision.HISTORY)["rows"]}
    require(not args.output.exists() and not args.output.is_symlink(), "output already exists")
    startup(args)
    verify_disk(args.output.parent,max(r["min_free_before_bytes"] for r in requests))
    args.output.mkdir(mode=0o700)
    done = []
    progress = dict(stage="loader",first=None)
    try:
        with tempfile.TemporaryDirectory(prefix="mini-kit-") as work:
            stage = prepare(args,Path(work))
            write_new(args.output/"batch.json",dict(
                requested=[[d["first"],d["blocks"]] for d in requests],cpu="f68cd9ff-4-threads",
                corpus=precision.MINI["corpus"],history_sha256=precision.HISTORY,loader=stage[3]))
            for dims in requests:
                first = dims["first"]
                progress.update(first=first,stage="reserve")
                verify_disk(args.output,dims["min_free_before_bytes"])
                target = args.output/f"shard-{first}"
                with tempfile.TemporaryDirectory(dir=args.output,prefix=".pending-") as tmp:
                    pending = Path(tmp)/"evidence"
                    pending.mkdir(mode=0o700)
                    with tempfile.TemporaryDirectory(dir=tmp,prefix="spool-") as spool:
                        progress["stage"] = "capture"
                        capture_one(args,stage,dims,history[first],pending,Path(spool),progress)
                        progress["stage"] = "verification"
                        verify_output(args,pending,first)
                        progress["stage"] = "retirement"
                    require(not Path(spool).exists(), "temporary logits retained")
                    progress["stage"] = "publish"
                    require(not target.exists() and not target.is_symlink(), "shard collision")
                    pending.rename(target)
                    done.append(first)
        progress["stage"] = "completion"
        result = dict(requested_first_chunks=list(args.first), completed_first_chunks=done)
        write_new(args.output/"complete.json",result)
        return result
    except BaseException as error:
        reason = str(error)[:160] if isinstance(error,ValueError) else type(error).__name__
        with suppress(OSError):
            write_new(args.output/"failure.json",dict(**progress,type=type(error).__name__,
                      reason=reason,completed_first_chunks=done))
        raise
