"""Two supervised pool owners. Only fixed-size host chunks cross IPC."""
from array import array
import csv
from hashlib import sha256, shake_256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns as now

BLOCK = 256 << 10
CAP = 16 * BLOCK
HERE = Path(__file__).resolve().parent
GOLD = "5f513053770a6d7a743da3f0c816e68727ebd538299ce7652d833f9d78947d6e"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True)


def blocks(n):
    require(type(n) is int and 0 < n <= CAP, "invalid tensor extent")
    return range((n+BLOCK-1)//BLOCK)


def admit(row, pd, pid):
    require(all(type(row[k]) is int and row[k] > 0 for k in ("owner","generation","stream","pid"))
            and type(row["pd"]) is int and (row["pd"],row["pci"],row["capacity"],row["pid"]) ==
            (pd,256,CAP,pid), "invalid pool owner")


class Session:
    """One contiguous byte tensor per PD. Assignments replace the destination tensor."""
    def __init__(self, root, worker=HERE/"k2rt-transfer", pds=(0,1)):
        require(pds in ((0,1),(1,),(0,)) and all(type(p) is int for p in pds), "PDs")
        self.root, self.worker, self.pds = Path(root), Path(worker).resolve(), pds
        self.procs, self.extent = {}, {}
        self.closed = False

    def __enter__(self):
        require(not self.closed and not self.procs, "session already used")
        self.root.mkdir(exist_ok=True)
        try:
            for pd in self.pds:
                d = self.root / f"pd{pd}"
                d.mkdir()
                with (d/"stderr.log").open("xb") as err:
                    p = subprocess.Popen([str(self.worker), str(pd)], cwd=d, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=err)
                self.procs[pd] = p
                line = p.stdout.readline()
                require(line, "owner initialization failed")
                row = json.loads(line)
                admit(row,pd,p.pid)
                save(d/"ready.json",row)
            require(all(p.poll() is None for p in self.procs.values()), "owner unavailable")
            return self
        except BaseException:
            self._close(False)
            raise

    def _close(self, success):
        self.closed = True
        for p in self.procs.values():
            try:
                if success:
                    p.stdin.write(b"Q\0")
                p.stdin.close()
            except BrokenPipeError:
                pass
        failed = []
        for pd,p in self.procs.items():
            tail = p.stdout.read()
            p.stdout.close()
            rc = p.wait()
            (self.root/f"pd{pd}"/"result.json").write_bytes(tail)
            if rc != 0:
                failed.append((pd,rc))
        if success:
            require(not failed, f"owner close failed {failed}")

    def __exit__(self, exc, *_):
        self._close(exc is None)

    def _owner(self,pd):
        require(not self.closed and type(pd) is int and pd in self.procs, "PD unavailable")
        return self.procs[pd]

    def _read(self,pd,slot):
        p = self._owner(pd)
        p.stdin.write(bytes((82,slot)))
        p.stdin.flush()
        data = p.stdout.read(BLOCK)
        require(len(data)==BLOCK, "truncated read")
        return data

    def _write(self,pd,slot,data):
        require(len(data)==BLOCK, "chunk length")
        p = self._owner(pd)
        p.stdin.write(bytes((87,slot)))
        p.stdin.write(data)
        p.stdin.flush()
        require(p.stdout.read(1)==b"K", "upload did not complete")

    def _source(self,pd,n):
        self._owner(pd)
        chunks = blocks(n)
        require(self.extent.get(pd)==n, "source not initialized at requested extent")
        return chunks

    def put(self,pd,data):
        self._owner(pd)
        buf = memoryview(data).cast("B")
        chunks = blocks(len(buf))
        self.extent.pop(pd,None)
        for i in chunks:
            chunk = buf[i*BLOCK:(i+1)*BLOCK]
            self._write(pd,i,chunk if len(chunk)==BLOCK else bytes(chunk).ljust(BLOCK,b"\0"))
        self.extent[pd] = len(buf)

    def get(self,pd,n):
        return b"".join(self._read(pd,i) for i in self._source(pd,n))[:n]

    def migrate(self,src,dst,n):
        """Copy the current tensor through host staging, retaining the source."""
        self._owner(dst)
        require(src!=dst, "same PD")
        chunks = self._source(src,n)
        self.extent.pop(dst,None)
        for i in chunks:
            self._write(dst,i,self._read(src,i))
        self.extent[dst] = n

    def all_gather(self,n):
        """Concatenate equally sized, block-aligned tensors in PD order on both owners."""
        require(type(n) is int and n% BLOCK==0 and 0<n<=CAP//2, "invalid shard extent")
        chunks = self._source(0,n)
        self._source(1,n)
        self.extent.clear()
        for i in chunks:
            a,b = self._read(0,i),self._read(1,i)
            self._write(0,i+len(chunks),b)
            self._write(1,i+len(chunks),b)
            self._write(1,i,a)
        self.extent = {0:2*n,1:2*n}

    def all_reduce_u32(self,n):
        """Little-endian uint32 sum modulo 2**32, host arithmetic, both destinations."""
        require(type(n) is int and not n%4 and sys.byteorder=="little" and
                array("I").itemsize==4, "expected little-endian uint32 tensor")
        chunks = self._source(0,n)
        self._source(1,n)
        self.extent.clear()
        for i in chunks:
            a,b = (array("I",self._read(pd,i)) for pd in (0,1))
            c = array("I",((x+y)&0xffffffff for x,y in zip(a,b))).tobytes()
            for pd in (0,1):
                self._write(pd,i,c)
        self.extent = {0:n,1:n}


def fixture(seed,n):
    return shake_256(seed.encode()).digest(n)


def copy_case(s):
    events = []
    def check(pd,expected):
        data = s.get(pd,len(expected))
        require(data==expected, "complete HBM readback mismatch")
        return sha256(data).hexdigest()

    for src in (0,1):
        a = fixture(f"migration{src}",CAP)
        s.put(src,a)
        s.put(1-src,bytes(CAP))
        start = now()
        s.migrate(src,1-src,CAP)
        stop = now()
        events.append(dict(op=f"copy{src}",start=start,stop=stop,digests=[check(1-src,a)]))
    a,b = fixture("gather0",CAP//2),fixture("gather1",CAP//2)
    s.put(0,a)
    s.put(1,b)
    start = now()
    s.all_gather(CAP//2)
    stop = now()
    events.append(dict(op="gather",start=start,stop=stop,digests=[check(pd,a+b) for pd in (0,1)]))
    a,b = fixture("reduce0",CAP),fixture("reduce1",CAP)
    s.put(0,a)
    s.put(1,b)
    start = now()
    s.all_reduce_u32(CAP)
    stop = now()
    expected = reduced(a,b)
    events.append(dict(op="sum",start=start,stop=stop,digests=[check(pd,expected) for pd in (0,1)]))
    return events


def reduced(a,b):
    # Independent little-endian reference using explicit unpack/modulo/pack.
    import struct
    return b"".join(struct.pack("<I",(x[0]+y[0])%4294967296)
                    for x,y in zip(struct.iter_unpack("<I",a),struct.iter_unpack("<I",b)))


def fc_case(s,mode,fc):
    d = s.root/mode
    d.mkdir()
    data = fixture("overlap",CAP)
    s.put(1,bytes(CAP))
    with (d/"stderr.log").open("xb") as err:
        p = subprocess.Popen([str(fc),"barrier","0","large"],cwd=d,stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE,stderr=err)
    try:
        require(p.stdout.readline()==b"READY\n" and p.poll() is None, "FC ready")
        def finish():
            require(p.stdout.readline()==b"DONE\n", "FC completion")
            tail = p.stdout.read()
            require(p.wait()==0, "FC exit")
            return tail, now()

        start = now()
        p.stdin.write(b"G")
        p.stdin.flush()
        if mode=="serial":
            tail,fc_done = finish()
        copy_start = now()
        s.put(1,data)
        back = s.get(1,CAP)
        copy_stop = now()
        if mode=="concurrent":
            tail,fc_done = finish()
        stop = now()
        require(back==data, "PD1 roundtrip mismatch")
        (d/"stdout.log").write_bytes(b"READY\nDONE\n"+tail)
        require(sha256((d/"y.bin").read_bytes()).hexdigest()==GOLD,"FC result")
        return dict(op=mode,start=start,stop=stop,copy_start=copy_start,copy_stop=copy_stop,
                    fc_done_observed=fc_done,digests=[sha256(back).hexdigest()],fc_pid=p.pid)
    finally:
        p.stdin.close()
        p.stdout.read()
        p.stdout.close()
        p.wait()


def run(root,mode,worker=HERE/"k2rt-transfer",fc=HERE.parent/"fc/k2rt-fc"):
    require(mode in ("copy","ab","ba"), "profile")
    with Session(root,worker,(0,1) if mode=="copy" else (1,)) as s:
        if mode=="copy":
            events = copy_case(s)
        else:
            events = [fc_case(s,{"a":"serial","b":"concurrent"}[letter],fc) for letter in mode]
    save(root/"run-transfer.json",dict(mode=mode,route="host-staged",events=events))
    return verify(root,mode,mapped=True)


def schedule(mode,pd):
    def seq(op,count=16):
        return [(op,i) for i in range(count)]
    if mode!="copy":
        return (seq("W")+seq("W")+seq("R"))*2
    operations = []
    for src in (0,1):
        operations += seq("W") + (seq("R") if src==pd else seq("W")+seq("R"))
    operations += seq("W",8)
    for i in range(8):
        operations += [("R",i),("W",i+8)]
        if pd==1:
            operations += [("W",i)]
    operations += seq("R")+seq("W")
    for i in range(16):
        operations += [("R",i),("W",i)]
    return operations+seq("R")


def verify_mapping(rows,pd,mapped):
    if rows[0][0] != "count":
        require(not mapped, "rank mapping trace missing")
        return [("device",0,pd,0,0)]
    _,rc,count,b,c = rows[0]
    require(rc==b==c==0 and 1<=count<=64 and len(rows)>=count+3, "visible device count")
    ids = []
    for slot,row in enumerate(rows[2:2+count]):
        op,rc,index,physical,extra = row
        require(op=="ordinal" and rc==extra==0 and index==slot and 0<=physical<2**31,
                "invalid visible device identity")
        ids.append(physical)
    require(len(set(ids))==count and pd in ids, "missing or duplicate physical device")
    slot = ids.index(pd)
    return [("count",0,count,0,0),("list",0,0,0,0),
            *(("ordinal",0,i,physical,0) for i,physical in enumerate(ids)),
            ("device",0,slot,0,0),("attr",0,slot,0,0x100),("attr",0,slot,4,0),
            ("attr",0,slot,1,pd),("attr",0,slot,3,pd)]


def verify_owner(root,mode,pd,*,mapped=False):
    d = root/f"pd{pd}"
    ready = json.loads((d/"ready.json").read_text())
    end = json.loads((d/"result.json").read_text())
    admit(ready,pd,end["pid"])
    require(all(ready[k]==end[k] for k in ("pd","pid","owner","stream","generation")), "owner changed")
    with (d/"xre.csv").open(newline="") as f:
        reader = csv.reader(f)
        require(next(reader)==["op","rc","a","b","c"],"trace header")
        rows = [(op,int(rc),int(a),int(b),int(c)) for op,rc,a,b,c in reader]
    require(len(rows)>=5, "trace length")
    prefix = verify_mapping(rows,pd,mapped)
    require(len(rows)>=len(prefix)+4, "trace length after device selection")
    base,stream = rows[len(prefix)+1][3],ready["stream"]
    require(base>0 and base%64==0 and base+CAP<2**64, "HBM allocation")
    expected = prefix + [("create",0,stream,0,0),("alloc",0,CAP,base,0)]
    h2d = d2h = 0
    for op,slot in schedule(mode,pd):
        if op=="W":
            h2d += BLOCK
            expected += [("H2D",0,BLOCK,base+slot*BLOCK,0),("wait",0,0,0,0)]
        else:
            d2h += BLOCK
            expected += [("D2H",0,BLOCK,base+slot*BLOCK,0)]
    expected += [("free",0,base,0,0),("destroy",0,stream,0,0)]
    require(rows==expected, "SDK trace differs from requested transfer plan")
    require((end["h2d"],end["d2h"],end["free_bytes"],end["consumed"],end["release"])==
            (h2d,d2h,CAP,1,0),"completion counters")
    return end


def verify(root,mode,*,mapped=False):
    root = Path(root)
    require(mode in ("copy","ab","ba"),"profile")
    report = json.loads((root/"run-transfer.json").read_text())
    require(report["mode"]==mode and report["route"]=="host-staged", "invalid path")
    owners = [verify_owner(root,mode,pd,mapped=mapped) for pd in ((0,1) if mode=="copy" else (1,))]
    require(len({o["pid"] for o in owners})==len(owners),"rank pid")
    if mode=="copy":
        gold = {"copy0":fixture("migration0",CAP),"copy1":fixture("migration1",CAP),
                "gather":fixture("gather0",CAP//2)+fixture("gather1",CAP//2),
                "sum":reduced(fixture("reduce0",CAP),fixture("reduce1",CAP))}
    else:
        gold = [{"a":"serial","b":"concurrent"}[k] for k in mode]
    require([e["op"] for e in report["events"]]==list(gold), "work order")
    last = 0
    wall = {}
    for e in report["events"]:
        name,start,stop = e["op"],e["start"],e["stop"]
        require(last<start<stop, "non-monotone timings")
        last = stop
        wall[name] = stop-start
        payload = gold[name] if mode=="copy" else fixture("overlap",CAP)
        require(e["digests"]==[sha256(payload).hexdigest()]*(2 if name in ("gather","sum") else 1),
                "complete result hash")
        if mode!="copy":
            d = root/name
            require(sha256((d/"y.bin").read_bytes()).hexdigest()==GOLD, "FC oracle")
            lines = (d/"stdout.log").read_text().splitlines()
            require(lines[:2]==["READY","DONE"] and
                    lines[-1]=="PASS pd=0 rounds=6 allocations=6 frees=6 guards=12","FC close")
            header = lines.index("pd,m,n,k,round,submit_ns,through_wait_ns")
            rows = list(csv.DictReader(lines[header:-1]))
            require(len(rows)==6 and e["fc_pid"]>0 and e["fc_pid"]!=owners[0]["pid"],"FC rank")
            for i,r in enumerate(rows):
                require([int(r[k]) for k in ("pd","m","n","k","round")]==[0,1024,4096,4096,i]
                        and 0<int(r["submit_ns"])<=int(r["through_wait_ns"]),"FC work")
            a,b,f = e["copy_start"],e["copy_stop"],e["fc_done_observed"]
            require(start<=a<b<=stop and start<f<=stop and
                    (f<=a if name=="serial" else b<=f) and
                    sum(int(r["through_wait_ns"]) for r in rows)<=f-start,"timing containment")
    return dict(mode=mode,route="host-staged",owners=owners,wall_ns=wall,
                chunk_bytes=BLOCK,tensor_bytes=CAP,clock="CLOCK_MONOTONIC")


if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1] in ("--verify", "--verify-mapped"):
        result = verify(Path(sys.argv[2]),sys.argv[3],mapped=sys.argv[1]=="--verify-mapped")
    elif len(sys.argv)==2:
        result = run(Path.cwd(),sys.argv[1],fc=HERE.parent/"fc/k2rt-fc")
    else:
        raise SystemExit("transfer.py [--verify DIR|--verify-mapped DIR] copy|ab|ba")
    print(json.dumps(result,sort_keys=True))
