"""Offline validation of a single, fenced peer-copy measurement. No device operations."""
from decimal import Decimal
import re


EVENT = re.compile(r"\[(\d+\.\d+)\].*?\[xpu_([01])\] P2P direct ok src=0x([0-9a-f]+) dst=0x([0-9a-f]+) sz=0x([0-9a-f]+) cycles=(\d+)\s*$")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def match_copy(record, kernel_lines, snapshots):
    """Inputs must originate from an independently bound exclusive capture on one boot.

    The independently verified capture must bind its start and completion stamps
    to the same clock as the kernel log. Raw buffer snapshots
    are complete owned allocations, including both guards. Never authorizes execution.
    """
    n = record["bytes"]
    check(type(n) is int and 0<n<2**32 and n%4096==0,"unaligned copy size")
    start,complete = record["start_ns"],record["completed_ns"]
    check(all(type(x) is int and x>=0 for x in (start,complete)) and start<complete
          and record["clock"]=="verified_printk_timebase_ns","invalid clock intervals")
    check(type(record["owner"]) is int and record["owner"]>0,"invalid allocation owner")
    check(record["source_pd"] in (0,1) and type(record["source_pd"]) is int and
          type(record["destination_pd"]) is int and record["destination_pd"]==1-record["source_pd"],
          "expected two distinct physical domains")
    check(record["direct"]==1 and record["stub"]==0 and record["synchronized"] is True,"missing route prerequisites")
    addresses=[]
    for key in ("source","destination"):
        lease=record[key]
        check(lease["pd"]==record[key+"_pd"] and lease["owner"]==record["owner"] and
              type(lease["generation"]) is int and lease["generation"]>0,"owner/lease")
        off,size,base=lease["offset"],lease["allocation_bytes"],lease["base"]
        check(all(type(x) is int for x in (off,size,base)) and base>0 and 0<off<off+n<size and
              base+size<=2**64,"payload/guard extent")
        pre,post=snapshots[key+"_before"],snapshots[key+"_after"]
        check(len(pre)==len(post)==size and pre[:off]==post[:off] and pre[off+n:]==post[off+n:],"corrupt guard")
        addresses.append(base+off)
    s,d=record["source"]["offset"],record["destination"]["offset"]
    payload=snapshots["source_before"][s:s+n]
    poisoned=snapshots["destination_before"][d:d+n]
    check(len(set(payload))>1 and all(payload[i:i+64]!=poisoned[i:i+64] for i in range(0,n,64)),
          "transfer pattern or destination poison cannot identify the full copy")
    check(snapshots["source_before"]==snapshots["source_after"]
          and snapshots["destination_after"][d:d+n]==payload,"payload verification")
    events=[]
    for line in kernel_lines:
        if "P2P direct" not in line:
            continue
        clock=re.search(r"\[(\d+\.\d+)\]",line)
        check(clock is not None,"missing driver clock")
        clock_value=Decimal(clock[1])
        resolution=Decimal(1).scaleb(clock_value.as_tuple().exponent)*1_000_000_000
        check(resolution>=1,"unsupported sub-nanosecond timestamp")
        stamp=int(clock_value*1_000_000_000)
        last_possible=stamp+int(resolution)-1
        if last_possible>=start and stamp<=complete:
            check(start<=stamp and last_possible<=complete,"driver clock precision straddles capture fence")
            m=EVENT.search(line)
            check(m is not None,"failed, ambiguous or fallback driver record")
            events.append((int(m[2]),int(m[3],16),int(m[4],16),int(m[5],16)))
    check(events==[(record["source_pd"],*addresses,n)],"driver event does not identify this transfer")
    return {"path":"driver_direct","evidence":"matched event and payload within supplied capture",
            "bytes":n,"elapsed_ns":complete-start,"GB_per_s":n/(complete-start),
            "scope":"caller submission through synchronized destination","authorization":False}
