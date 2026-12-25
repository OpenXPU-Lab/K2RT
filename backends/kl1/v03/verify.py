"""CPU-only SDK evidence. Synthetic XRE never interprets a kernel image."""

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import threading

from native import (Allocate, Argument, Backend, BufferWait, Check, Configure, CreateFunc,
                    Destroy, Domains, Download, ENTRY_NAMES, FunctionCall, Handle, Launch,
                    Native, Range, Release, Select, Sequence, Setup, Upload, Xre, c, pinned)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="ascii")


def catalog(root):
    sys.path.insert(0, str(root / "src/tools/kl1"))
    from extract_image import image
    manifest = root / "evidence/runtime/images.json"
    entries = {}
    for name in ENTRY_NAMES:
        short = name.removeprefix("k2rt_v03_")
        tree = "quant" if name.endswith("_q8") else "ops"
        a = root / "evidence" / tree / "build-a" / short
        b = root / "evidence" / tree / "build-b" / short
        payload = a.with_suffix(".bin").read_bytes()
        assert payload == b.with_suffix(".bin").read_bytes()
        assert payload == image(a.with_suffix(".elf").read_bytes())
        assert payload == image(b.with_suffix(".elf").read_bytes())
        asm = a.with_suffix(".asm").read_text()
        assert re.search(r"^00000000 _start:", asm, flags=re.MULTILINE)
        assert re.search(r"^00000004 " + name + r":", asm, flags=re.MULTILINE)
        entries[name] = {
            "path": "../" + tree + "/build-a/" + short + ".bin", "sha256": sha(payload),
            "payload_bytes": len(payload), "pc": 0,
            "elf_a_sha256": file_sha(a.with_suffix(".elf")),
            "elf_b_sha256": file_sha(b.with_suffix(".elf")),
        }
    write_json(manifest, {
        "schema": "k2rt.kl1.offline.v03.images", "device_enabled": False, "entries": entries,
    })
    return manifest, entries


@dataclass
class Allocation:
    base: int
    size: int
    slot: int
    writes: dict = field(default_factory=dict)


class Capture:
    def __init__(self, native, entries, retire=True):
        self.n = native
        self.entries = entries
        self.session = Handle()
        self.args = []
        self.serial = 0
        self.failure = None
        self.mode = None
        self.current = None
        self.functions = [{}, {}]
        self.allocs = [{}, {}]
        # Force identical numerical device addresses across independent PDs.
        self.next_base = [0x3501000000, 0x3501000000]
        self.streams = (0x7100, 0x7200)
        self.generations = (190, 191)
        self.queue = [0, 0]
        self.counter = [0, 0]
        self.uploads = self.downloads = self.destroyed = self.waits = self.freed = 0
        self.ops = []
        self.expected = []
        self.want_copy = []
        self.arena_slots = [{},{}]
        self.trace = []
        self.cross = None
        self.constant_ledger = None

        def guard(ctype, method):
            def catch(*args):
                try:
                    return method(*args)
                except Exception as exc:
                    if self.failure is None:
                        self.failure = exc
                    return 997
            return ctype(catch)

        self.xre = Xre(1,c.sizeof(Xre),guard(CreateFunc,self.bind),guard(Configure,self.configure),
                       guard(Argument,self.argument),guard(FunctionCall,self.launch),
                       guard(FunctionCall,self.fence),
                       guard(FunctionCall,self.retire) if retire else FunctionCall())
        self.provider = Domains(1,c.sizeof(Domains),711,guard(Select,self.select))
        self.backends = [Backend(
            1,c.sizeof(Backend),pd,0,self.generations[pd],self.streams[pd],100+pd,
            guard(Check,self.check),guard(Allocate,self.alloc),guard(Release,self.release),
            guard(Upload,self.upload),Setup(),Launch(),guard(BufferWait,self.buffer_wait),
            guard(Download,self.download),guard(Destroy,self.destroy),
        ) for pd in range(2)]
        self.require("session_create", self.n.session_create(
            c.byref(self.xre),c.byref(self.provider),c.byref(self.session),
        ))

    def require(self, operation, status):
        if self.failure is not None:
            raise RuntimeError(operation) from self.failure
        self.n.require(operation, status)

    def open(self, pds):
        for pd in pds:
            self.require("take_domain", self.n.take_domain(self.session,c.byref(self.backends[pd])))

    def select(self, user, pd):
        assert user==711 and pd in (0,1)
        assert not any(self.queue) or self.current==pd
        self.current=pd
        return 0

    def check(self,user,pd,generation,stream):
        assert user==100+pd and pd==self.current
        assert generation==self.generations[pd] and stream==self.streams[pd]
        return 0

    def alloc(self,user,slot,size,out):
        pd=self.current
        assert user==100+pd and not any(self.queue)
        base=self.next_base[pd]
        if self.mode=="aperture":
            base=0x35ffffffc0
        self.next_base[pd]+=(size+63)&~63
        self.allocs[pd][base]=Allocation(base,size,slot)
        out[0]=base
        return 0

    def locate(self,address,size):
        for mem in self.allocs[self.current].values():
            if mem.base<=address and address+size<=mem.base+mem.size:
                return mem
        raise AssertionError(("missing allocation",self.current,hex(address),size))

    def release(self,user,slot,base):
        assert user==100+self.current and not any(self.queue)
        assert self.allocs[self.current][base].slot==slot
        del self.allocs[self.current][base]
        self.freed+=1
        return 0

    def bind(self,out,addr,extent,pc,words,hash_value,name,on_device):
        name=name.decode()
        spec=self.entries[name]
        pad=self.locate(addr,extent).writes[0]
        assert pc==hash_value==0 and on_device and len(pad)==extent and extent%64==0
        assert sha(pad[:spec["payload_bytes"]])==spec["sha256"]
        assert not any(pad[spec["payload_bytes"]:])
        expected={"k2rt_v03_rope_k_append":10, "k2rt_v03_causal_softmax":6}
        default=9 if name.endswith("_q8") else 8 if name.endswith((
            "attention_scores","attention_values","cache_append",
        )) else 7
        assert words==expected.get(name,default)
        token=200+ENTRY_NAMES.index(name)
        self.functions[self.current][token]=name
        out[0]=token
        return 0

    def configure(self,clusters,cores,stream):
        assert (clusters,cores)==(4,16) and stream==self.streams[self.current]
        self.args=[]
        return 771 if self.mode=="config" and self.serial==1 else 0

    def argument(self,address,size,offset):
        assert size in (4,8) and address is not None
        self.args.append((offset,size,c.string_at(address,size)))
        return 772 if self.mode=="argument" and self.serial==1 and offset==8 else 0

    def launch(self,handle):
        pd=self.current
        row=self.expected.pop(0)
        assert (row[0],row[1])==(pd,self.functions[pd][handle])
        expected, offset = [], 0
        by_slot={m.slot:m for m in self.allocs[pd].values()}
        for param in row[2]:
            if param.startswith("P:"):
                arena,off,size=map(int,param[2:].split(":"))
                slot=self.arena_slots[pd][arena]
                assert off+size<=by_slot[slot].size
                arg=struct.pack("<Q",by_slot[slot].base+off)
            else:
                arg=struct.pack("<I",int(param[2:]))
            expected.append((offset,len(arg),arg))
            offset+=len(arg)
        assert expected==self.args
        self.trace.append([pd,row[1],[[off,n,b.hex()] for off,n,b in self.args]])
        self.serial+=1
        self.queue[pd]+=1
        self.counter[pd]+=1
        return 773 if self.mode=="launch" and self.serial==2 else 0

    def fence(self,stream):
        pd=self.current
        assert stream==self.streams[pd] and self.queue[pd]>0
        if self.mode=="wait":
            return 774
        self.ops.append(["wait",pd,self.queue[pd]])
        self.queue[pd]=0
        self.waits+=1
        return 0

    def upload(self,user,address,src,size):
        pd=self.current
        assert user==100+pd and not any(self.queue)
        m=self.locate(address,size)
        data=c.string_at(src,size)
        if self.cross and m.slot==self.arena_slots[pd].get(2):
            assert (pd,address-m.base,data)==self.cross
            self.cross=None
            self.ops.append(["copy_upload",pd,size])
            if self.mode=="copy":
                return 775
        if self.constant_ledger is not None and m.slot==0:
            self.constant_ledger.append([pd,address-m.base,size,sha(data)])
        else:
            m.writes[address-m.base]=data
        self.uploads+=size
        return 0

    def download(self,user,address,dst,size):
        pd=self.current
        assert user==100+pd and not any(self.queue)
        m=self.locate(address,size)
        offset=address-m.base
        data=m.writes.get(offset)
        if data is None:
            data=bytes([(5+pd+m.slot+self.serial)%251])*size
        assert len(data)==size
        if self.want_copy and m.slot==self.arena_slots[pd].get(2):
            src_pd,src_off,dst_pd,dst_off,expected_size=self.want_copy.pop(0)
            assert (pd,offset,size)==(src_pd,src_off,expected_size)
            self.cross=(dst_pd,dst_off,data)
            self.ops.append(["copy_download",pd,size])
        c.memmove(dst,data,size)
        self.downloads+=size
        return 0

    def buffer_wait(self,user,channel):
        assert user==100+self.current and not any(self.queue)
        return 776 if self.mode=="copy" else 0

    def retire(self,fn):
        assert not any(self.queue)
        del self.functions[self.current][fn]
        return 0

    def destroy(self,user):
        assert user==100+self.current and not self.allocs[self.current]
        assert not self.functions[self.current]
        self.destroyed+=1
        return 0

    def schedule(self,data):
        self.expected=[]
        self.want_copy=[]
        arenas=[set(),set()]
        for line in data.decode().splitlines():
            k,*fields=line.split("\t")
            if k=="A":
                arenas[int(fields[0])].add(int(fields[1]))
            if k=="K":
                self.expected.append((int(fields[0]),fields[1],fields[2:]))
            if k=="C":
                a,_,off,b,_,dst,n=map(int,fields)
                self.want_copy.append((a,off,b,dst,n))
        self.arena_slots=[{arena: slot for slot,arena in enumerate(sorted(row))} for row in arenas]


def manifest_check(root,native,images,entries,label,model=None):
    manifest=root/"evidence"/label/"plan.json"
    if not manifest.exists():
        return None
    spec=json.loads(manifest.read_bytes())
    audit=Capture(native,entries)
    audit.open(pd for pd,row in enumerate(spec["arenas"]) if any(row))
    seq=Sequence(native,audit.session,manifest,file_sha(manifest),spec["weights_sha256"])
    seq.prepare_images(images,file_sha(images),list(zip(audit.generations,audit.streams)))
    model_upload=None
    if model is None:
        # Weight and kernel numerical replay are separate in the remaining profiles.
        seq.weights_loaded=True
    else:
        audit.constant_ledger=[]
        seq.load_model(model)
        observed=audit.constant_ledger
        audit.constant_ledger=None
        expected=[]
        with model.open("rb") as stream:
            for row in sorted(spec["weights"].values(),key=lambda weight: weight["file_offset"]):
                source,n=row["file_offset"],row["nbytes"]
                for off in range(0,n,1<<20):
                    stream.seek(source+off)
                    payload=stream.read(min(1<<20,n-off))
                    expected.extend([pd,dest[1]+off,len(payload),sha(payload)]
                                    for pd,dest in row["destinations"])
        assert observed==expected
        model_upload={"model_sha256":spec["weights_sha256"],"weights":len(spec["weights"]),
                      "chunk_calls":len(observed),"bytes":sum(span[2] for span in observed),
                      "independent_ledger_sha256":sha(json.dumps(expected,separators=(",",":")).encode())}
    submissions=[]
    for i,step in enumerate(spec["steps"]):
        t=step["symbols"]["T"]
        data=pinned(manifest.parent / step["file"],step["sha256"])
        audit.schedule(data)
        start=len(audit.trace)
        start_ops=len(audit.ops)
        wanted=len(audit.expected)
        result=seq.append(range(t),bytes(512*t))
        assert len(result)==4*130560
        assert not audit.expected and not audit.want_copy
        assert seq.index==i+1 and seq.committed==step["symbols"]["P"]+t
        rows=audit.trace[start:]
        assert len(rows)==wanted
        digest=sha(json.dumps(rows,separators=(",",":")).encode())
        submissions.append({
            "step": i, "plan_sha256": step["sha256"], "selected_T": t,
            "committed_after_tail": seq.committed, "launches": len(rows),
            "argument_trace_sha256": digest, "operations": audit.ops[start_ops:],
        })
        assert not any(audit.queue)
    info=native.state(audit.session)
    assert info["accepted"]==info["launches_attempted"]==len(audit.trace)
    assert info["waits"]==audit.waits and info["h2d_bytes"]==audit.uploads and info["d2h_bytes"]==audit.downloads
    assert not info["failed"]
    seq.free_plans()
    audit.require("close",native.close(c.byref(audit.session)))
    assert not audit.session and not any(audit.allocs) and not any(audit.functions)
    return {"sha256": file_sha(manifest),"model_upload":model_upload,"steps": submissions,"counters": info,
            "released_owners": audit.destroyed,"released_allocations": audit.freed}


PARTIAL = (b"K2RT-V03-PLAN\t1\nA\t0\t2\t24576\nA\t1\t2\t24576\n"
           b"K\t0\tk2rt_v03_add\tP:2:0:8192\tP:2:8192:8192\tP:2:16384:8192\tU:1\n")


def fault_checks(root,native,entries,retired_event=None):
    results = {}
    data = PARTIAL + PARTIAL[PARTIAL.index(b"K\t0"):]*2 + b"C\t0\t2\t0\t1\t2\t0\t8192\n"
    plan=native.decode(data,sha(data))
    payload=(root/"evidence/ops/build-a/add.bin").read_bytes()
    from native import Image
    cases = {"config": (4,1,1), "argument": (5,1,1), "launch": (6,1,2),
             "wait": (7,3,3), "copy": (8,3,3)}
    for mode,(op,prefix,attempts) in cases.items():
        audit=Capture(native,entries)
        audit.open((0,1))
        wrong_thread=[]
        def owner_mismatch():
            wrong_thread.append(native.take_domain(audit.session,c.byref(audit.backends[0])))
        thread=threading.Thread(target=owner_mismatch)
        thread.start()
        thread.join()
        assert wrong_thread==[-4]
        audit.require("alloc",native.alloc(audit.session,native.plan_arenas(plan).contents))
        policy=Image(0,ENTRY_NAMES.index("k2rt_v03_add"),len(payload),0,
                     audit.generations[0],audit.streams[0],sha(payload).encode())
        audit.require("bind",native.bind(audit.session,c.byref(policy),payload,len(payload)))
        audit.mode=mode
        audit.schedule(data)
        assert native.submit(audit.session,plan)==-6
        retained=native.state(audit.session)
        assert (retained["operation"],retained["accepted"],retained["launches_attempted"])==(op,prefix,attempts), (mode,retained,audit.failure)
        assert retained["launch_ambiguous"]==(mode=="launch")
        assert retained["pending_pd_mask"]==(mode!="copy")
        assert audit.freed==audit.destroyed==0
        assert native.submit(audit.session,plan)==-5
        assert native.close(c.byref(audit.session))==-3
        assert audit.freed==audit.destroyed==0
        if mode in ("wait","copy"):
            assert native.drain(audit.session)==-6
            assert audit.freed==audit.destroyed==0
        audit.mode=None
        audit.require("drain",native.drain(audit.session))
        drained=native.state(audit.session)
        assert drained["failed"] and not drained["launch_ambiguous"] and not drained["pending_pd_mask"]
        assert drained["sdk"]==retained["sdk"] and drained["accepted"]==prefix
        audit.require("close",native.close(c.byref(audit.session)))
        assert audit.destroyed==2 and audit.freed==3
        results[mode]={"before_drain": retained,"after_drain": drained,
                       "released_after_drain": audit.freed}
    audit=Capture(native,entries)
    audit.open((0,1))
    audit.mode="aperture"
    assert native.alloc(audit.session,native.plan_arenas(plan).contents)==-9
    assert native.state(audit.session)["operation"]==2
    audit.require("aperture close",native.close(c.byref(audit.session)))
    assert audit.freed==1 and audit.destroyed==2

    audit=Capture(native,entries)
    audit.open((0,1))
    audit.require("alloc",native.alloc(audit.session,native.plan_arenas(plan).contents))
    wrong=bytes([payload[0]^255])+payload[1:]
    images = {"same_extent": wrong, "candidate_padded": payload+bytes(64),
              "arbitrary_old": b"old "+bytes(len(payload)-4)}
    if retired_event is not None:
        receipt = pinned(retired_event,"db3bb44e265aba3e19fee3b7f117241d1370556b869368210d52cc7e73bede19")
        known_sha = "65ed3db541a577aa4369df7f613e8a9771502745f4d80e1da027263284df1360"
        saved, = (row for row in json.loads(receipt)["embedded"] if row["sha256"]==known_sha)
        retired = bytes.fromhex(saved["bytes_hex"])
        assert len(retired)==1752 and sha(retired)==known_sha
        images["archived_retired_raw"] = retired
        images["archived_retired_padded"] = retired.ljust((len(retired)+63)&~63,b"\0")
    for variant,changed in images.items():
        before=(audit.uploads,audit.downloads,sum(map(len,audit.allocs)))
        rejected=Image(0,policy.entry,len(changed),0,audit.generations[0],audit.streams[0],sha(changed).encode())
        assert native.bind(audit.session,c.byref(rejected),changed,len(changed))==-5
        assert before==(audit.uploads,audit.downloads,sum(map(len,audit.allocs)))
        results["image_"+variant] = {"sha256":sha(changed),"unexpected_allocations":0,"status":-5}
    audit.require("wrong preimage close",native.close(c.byref(audit.session)))

    audit=Capture(native,entries,retire=False)
    audit.open((0,1))
    audit.require("alloc",native.alloc(audit.session,native.plan_arenas(plan).contents))
    audit.require("bind",native.bind(audit.session,c.byref(policy),payload,len(payload)))
    audit.schedule(data)
    audit.require("submit",native.submit(audit.session,plan))
    assert native.close(c.byref(audit.session))==-3
    assert audit.freed==audit.destroyed==0
    results["unavailable_sdk_retirement"]={"close":-3,"releases":0}
    native.plan_free(plan)

    edits = {
        "bad_hash": (data, "0"*64, -5),
        "one_byte_short": (data.replace(b"P:2:0:8192",b"P:2:0:8191",1),None,-1),
        "scalar_out_of_bounds": (data.replace(b"U:1",b"U:29",1),None,-1),
        "pointer_misaligned": (data.replace(b"P:2:0:8192",b"P:2:1:8192",1),None,-1),
        "overlapping_output": (data.replace(b"P:2:16384:8192",b"P:2:0:8192",1),None,-1),
        "wrong_entry": (data.replace(b"k2rt_v03_add",b"k2rt_v03_fake",1),None,-1),
        "wrong_domain": (data.replace(b"K\t0\t",b"K\t2\t",1),None,-1),
        "wrong_format": (data.replace(b"PLAN\t1",b"PLAN\t2",1),None,-2),
        "arena_duplicate": (data.replace(b"A\t1\t2",b"A\t0\t2",1),None,-1),
        "embedded_nul": (data.replace(b"8192",b"81\0" + b"2",1),None,-1),
    }
    for name,(content,digest,code) in edits.items():
        rejected=Handle()
        got=native.plan_decode(content,len(content),(digest or sha(content)).encode(),c.byref(rejected))
        assert got==code and not rejected
        results[name]=got
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--retired-event",type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    images,entries=catalog(root)
    lib=root/"machine/runtime/libk2rt-v03-native.so"
    native=Native(lib)
    full={name:manifest_check(root,native,images,entries,name,args.model if name=="graph" else None)
          for name in ("graph","single","last")}
    write_json(root/"evidence/runtime/host.json",{
        "device_enabled": False, "native_executor_sha256": file_sha(lib),
        "rust_owner_sha256": file_sha(lib.with_name("libk2rt.so")),
        "image_catalog_sha256": file_sha(images), "full_graphs": full,
        "faults": fault_checks(root,native,entries,args.retired_event),
        "scope": "Actual C/Rust owner and real image bytes. CPU XRE ABI capture, no kernel arithmetic.",
    })
    print("K2RT v0.3 host ABI, image readback, argument packing, tail wait and quarantine checks passed")


if __name__=="__main__":
    main()
