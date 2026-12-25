"""Cross-check generated address ranges with the Q8 query tile and archived GGUF catalog."""
import json
from pathlib import Path
import struct
import sys
from .paged_deploy import describe, bind_segments, append_ranges, emit_tables, PAGE, PITCH


def refuse(fn):
    try:
        fn()
    except (ValueError,MemoryError):
        return
    raise RuntimeError("unsafe placement accepted")


def exercise(catalog, target):
    budget = (8455716864,)*2
    reserve = (512<<20,)*2
    workloads = ((200004,), (200004,4096), (65536,65536), (4096,4096,4096))
    results = []
    for lengths in workloads:
        plan = describe(catalog,lengths,budget,reserve,128)
        where = target/("-".join(map(str,lengths)))
        emit_tables(plan,where)
        # Independent domains deliberately reuse identical numeric base addresses.
        bases = [[(i+1)<<32 for i,_ in enumerate(group)] for group in plan["segment_bytes"]]
        spans = bind_segments(plan,bases)
        weights = [r for r in plan["regions"] if r["kind"]=="weight"]
        assert len(weights)==catalog["tensors"]==851 and sum(r["size"] for r in weights)==5982713856
        assert all(n>=0 for n in plan["unassigned_after_reserve"])
        overlap = [row[:] for row in bases]
        overlap[0][1] = overlap[0][0]
        refuse(lambda:bind_segments(plan,overlap))
        cross = [row[:] for row in bases]
        cross[1][0] -= 64
        refuse(lambda:bind_segments(plan,cross))
        count = 0
        for page in plan["pages"]:
            seq = int(page["name"].split(".")[0][3:])
            n = lengths[seq]
            raw = (where/(page["name"]+".u32le")).read_bytes()
            slots = list(struct.unpack_from(f"<{page['logical_pages']}I",raw))
            assert slots==list(range((n+255)//256))
            assert not any(raw[4*len(slots):])
            pd,base,size = spans[page["name"]]
            assert base+64==bases[pd][page["segment"]]+page["table_offset"]
            for table in (slots,slots[::-1]):
                for start in range(0,n,127):
                    take = min(127,n-start)
                    fragments = append_ranges(page,start,take,table)
                    assert sum(f[3] for f in fragments)==take*4*576
                    for pos,group,offset,length in fragments:
                        physical = table[pos//PAGE]
                        index = ((physical*4+group)*PAGE+pos%PAGE)*PITCH
                        assert offset-page["table_offset"]==len(raw)+index
                        assert offset+length<=page["table_offset"]+size-128
                        assert length//PITCH+pos%PAGE<=PAGE
                        count += 1
            refuse(lambda:append_ranges(page,n,1,slots))
            refuse(lambda:append_ranges(page,0,1,[0]*len(slots)))
        results.append(dict(lengths=lengths,cut=plan["cut"],domains=plan["total_by_kind"],
                            segments=plan["segment_bytes"],spare=plan["unassigned_after_reserve"],
                            validated_fragments=count,weight_regions=len(weights),pages=len(plan["pages"])))
    refuse(lambda:describe(catalog,(200004,200004),budget,reserve,128))
    refuse(lambda:describe(catalog,(200193,),budget,reserve,128))
    refuse(lambda:describe(catalog,(200004,),budget,reserve,129))
    return results


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    folder = Path(sys.argv[2])
    results = exercise(json.loads(Path(sys.argv[1]).read_bytes()),folder)
    (folder/"summary.json").write_text(json.dumps(dict(verified=results,physical_allocations=0,
        double_200k="rejected",scope="computed addresses and table bytes only"),indent=2)+"\n")
    print(results[0])
